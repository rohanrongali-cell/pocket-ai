/*
 * Pocket: a tiny offline command-understanding model.
 * Pure JavaScript, no dependencies, no network. Runs in a browser or Node.
 *
 *   const model = new Pocket.PocketModel(meta, arrayBuffer);
 *   model.parse("wake me up at five am tomorrow")
 *   // { intent: "alarm_set", confidence: 0.98,
 *   //   slots: [{type: "time", value: "five am"}, {type: "date", value: "tomorrow"}], ms: 3.1 }
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) module.exports = factory();
  else root.Pocket = factory();
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  // ---------------------------------------------------------------------------
  // Tokenizer: BERT uncased (lowercase, strip accents, split punctuation) + WordPiece
  // ---------------------------------------------------------------------------

  function isPunctuation(ch) {
    const c = ch.codePointAt(0);
    if ((c >= 33 && c <= 47) || (c >= 58 && c <= 64) || (c >= 91 && c <= 96) || (c >= 123 && c <= 126)) return true;
    return /\p{P}/u.test(ch);
  }

  function isControl(ch) {
    if (ch === "\t" || ch === "\n" || ch === "\r") return false;
    return /\p{Cc}|\p{Cf}/u.test(ch);
  }

  // BERT gives every CJK ideograph its own token.
  function isCjk(c) {
    return (c >= 0x4e00 && c <= 0x9fff) || (c >= 0x3400 && c <= 0x4dbf) || (c >= 0x20000 && c <= 0x2a6df) ||
      (c >= 0x2a700 && c <= 0x2b73f) || (c >= 0x2b740 && c <= 0x2b81f) || (c >= 0x2b820 && c <= 0x2ceaf) ||
      (c >= 0xf900 && c <= 0xfaff) || (c >= 0x2f800 && c <= 0x2fa1f);
  }

  // One whitespace-separated word -> basic tokens.
  function basicTokens(word) {
    const cleaned = word.normalize("NFD").replace(/\p{Mn}/gu, "").toLowerCase();
    const out = [];
    let current = "";
    for (const ch of cleaned) {
      const code = ch.codePointAt(0);
      if (code === 0 || code === 0xfffd || isControl(ch)) continue;
      if (/\s/u.test(ch)) {
        if (current) out.push(current);
        current = "";
      } else if (isPunctuation(ch) || isCjk(code)) {
        if (current) out.push(current);
        out.push(ch);
        current = "";
      } else {
        current += ch;
      }
    }
    if (current) out.push(current);
    return out;
  }

  function wordPiece(token, vocabIndex, unkId) {
    const chars = Array.from(token);
    if (chars.length > 100) return [unkId];
    const ids = [];
    let start = 0;
    while (start < chars.length) {
      let end = chars.length;
      let found = -1;
      while (start < end) {
        let piece = chars.slice(start, end).join("");
        if (start > 0) piece = "##" + piece;
        const id = vocabIndex.get(piece);
        if (id !== undefined) {
          found = id;
          break;
        }
        end -= 1;
      }
      if (found < 0) return [unkId];
      ids.push(found);
      start = end;
    }
    return ids;
  }

  // ---------------------------------------------------------------------------
  // Math
  // ---------------------------------------------------------------------------

  // erf with max error 1.5e-7 (Abramowitz & Stegun 7.1.26), for exact-erf GELU.
  function erf(x) {
    const sign = x < 0 ? -1 : 1;
    const a = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * a);
    const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
    return sign * y;
  }

  // out[t, o] = b[o] + sum_i W[o, i] * x[t, i]     (W is row-major [rows, cols], like torch Linear)
  function linear(x, tokens, cols, W, b, rows) {
    const out = new Float32Array(tokens * rows);
    for (let t = 0; t < tokens; t++) {
      const xo = t * cols;
      const oo = t * rows;
      for (let o = 0; o < rows; o++) {
        const wo = o * cols;
        let sum = b ? b[o] : 0;
        for (let i = 0; i < cols; i++) sum += W[wo + i] * x[xo + i];
        out[oo + o] = sum;
      }
    }
    return out;
  }

  function layerNormInPlace(x, tokens, size, gamma, beta, eps) {
    for (let t = 0; t < tokens; t++) {
      const o = t * size;
      let mean = 0;
      for (let i = 0; i < size; i++) mean += x[o + i];
      mean /= size;
      let variance = 0;
      for (let i = 0; i < size; i++) {
        const d = x[o + i] - mean;
        variance += d * d;
      }
      const inv = 1 / Math.sqrt(variance / size + eps);
      for (let i = 0; i < size; i++) x[o + i] = (x[o + i] - mean) * inv * gamma[i] + beta[i];
    }
  }

  function softmaxInPlace(v, start, length) {
    let max = -Infinity;
    for (let i = 0; i < length; i++) if (v[start + i] > max) max = v[start + i];
    let sum = 0;
    for (let i = 0; i < length; i++) {
      const e = Math.exp(v[start + i] - max);
      v[start + i] = e;
      sum += e;
    }
    for (let i = 0; i < length; i++) v[start + i] /= sum;
  }

  // ---------------------------------------------------------------------------
  // Model
  // ---------------------------------------------------------------------------

  function PocketModel(meta, buffer) {
    if (meta.format !== "pocket-1") throw new Error("Unknown model format: " + meta.format);
    this.meta = meta;
    this.config = meta.config;
    this.intents = meta.intents;
    this.tags = meta.tags;
    this.vocabIndex = new Map();
    meta.vocab.forEach((token, id) => this.vocabIndex.set(token, id));
    this.clsId = this.vocabIndex.get("[CLS]");
    this.sepId = this.vocabIndex.get("[SEP]");
    this.unkId = this.vocabIndex.get("[UNK]");

    const tensors = {};
    let params = 0;
    for (const name in meta.tensors) {
      const entry = meta.tensors[name];
      const size = entry.shape.reduce((a, b) => a * b, 1);
      params += size;
      if (entry.dtype === "int8") {
        const q = new Int8Array(buffer, entry.offset, size);
        const scales = new Float32Array(buffer, entry.scale_offset, entry.shape[0]);
        if (name.endsWith("word_embeddings.weight")) {
          tensors[name] = { q: q, scales: scales, cols: entry.shape[1] }; // dequantized per looked-up row
        } else {
          const cols = entry.shape[1];
          const w = new Float32Array(size);
          for (let r = 0; r < entry.shape[0]; r++) {
            const s = scales[r];
            for (let c = 0; c < cols; c++) w[r * cols + c] = q[r * cols + c] * s;
          }
          tensors[name] = w;
        }
      } else {
        tensors[name] = new Float32Array(buffer, entry.offset, size);
      }
    }
    this.tensors = tensors;
    this.parameterCount = params;
  }

  PocketModel.prototype.encode = function (text) {
    const words = text.trim().split(/\s+/).filter(Boolean);
    const ids = [this.clsId];
    const firstPiece = [];
    const budget = this.config.max_len - 2;
    for (let w = 0; w < words.length; w++) {
      const pieces = [];
      for (const token of basicTokens(words[w])) pieces.push(...wordPiece(token, this.vocabIndex, this.unkId));
      if (pieces.length === 0 || ids.length - 1 + pieces.length > budget) {
        firstPiece.push(-1);
        if (pieces.length > 0) {
          for (let rest = w + 1; rest < words.length; rest++) firstPiece.push(-1);
          break;
        }
        continue;
      }
      firstPiece.push(ids.length);
      ids.push(...pieces);
    }
    ids.push(this.sepId);
    return { words: words, ids: ids, firstPiece: firstPiece };
  };

  PocketModel.prototype.forward = function (ids) {
    const T = this.tensors;
    const H = this.config.hidden;
    const heads = this.config.heads;
    const headSize = H / heads;
    const eps = this.config.layer_norm_eps;
    const n = ids.length;

    const word = T["encoder.embeddings.word_embeddings.weight"];
    const pos = T["encoder.embeddings.position_embeddings.weight"];
    const type = T["encoder.embeddings.token_type_embeddings.weight"];
    let x = new Float32Array(n * H);
    for (let t = 0; t < n; t++) {
      const row = ids[t] * word.cols;
      const s = word.scales[ids[t]];
      for (let i = 0; i < H; i++) x[t * H + i] = word.q[row + i] * s + pos[t * H + i] + type[i];
    }
    layerNormInPlace(x, n, H, T["encoder.embeddings.LayerNorm.weight"], T["encoder.embeddings.LayerNorm.bias"], eps);

    const scale = 1 / Math.sqrt(headSize);
    for (let l = 0; l < this.config.layers; l++) {
      const p = "encoder.encoder.layer." + l + ".";
      const q = linear(x, n, H, T[p + "attention.self.query.weight"], T[p + "attention.self.query.bias"], H);
      const k = linear(x, n, H, T[p + "attention.self.key.weight"], T[p + "attention.self.key.bias"], H);
      const v = linear(x, n, H, T[p + "attention.self.value.weight"], T[p + "attention.self.value.bias"], H);
      const context = new Float32Array(n * H);
      const scores = new Float32Array(n);
      for (let h = 0; h < heads; h++) {
        const ho = h * headSize;
        for (let i = 0; i < n; i++) {
          for (let j = 0; j < n; j++) {
            let dot = 0;
            for (let d = 0; d < headSize; d++) dot += q[i * H + ho + d] * k[j * H + ho + d];
            scores[j] = dot * scale;
          }
          softmaxInPlace(scores, 0, n);
          for (let d = 0; d < headSize; d++) {
            let sum = 0;
            for (let j = 0; j < n; j++) sum += scores[j] * v[j * H + ho + d];
            context[i * H + ho + d] = sum;
          }
        }
      }
      const attended = linear(context, n, H, T[p + "attention.output.dense.weight"], T[p + "attention.output.dense.bias"], H);
      for (let i = 0; i < attended.length; i++) attended[i] += x[i];
      layerNormInPlace(attended, n, H, T[p + "attention.output.LayerNorm.weight"], T[p + "attention.output.LayerNorm.bias"], eps);

      const I = this.config.intermediate;
      const inner = linear(attended, n, H, T[p + "intermediate.dense.weight"], T[p + "intermediate.dense.bias"], I);
      for (let i = 0; i < inner.length; i++) {
        const z = inner[i];
        inner[i] = 0.5 * z * (1 + erf(z / Math.SQRT2));
      }
      const output = linear(inner, n, I, T[p + "output.dense.weight"], T[p + "output.dense.bias"], H);
      for (let i = 0; i < output.length; i++) output[i] += attended[i];
      layerNormInPlace(output, n, H, T[p + "output.LayerNorm.weight"], T[p + "output.LayerNorm.bias"], eps);
      x = output;
    }
    return x;
  };

  // BIO tags over words -> [{type, value}]; a stray I- starts a new span (same rule as training-time scoring).
  function spansFromTags(words, tags) {
    const spans = [];
    let type = null;
    let parts = [];
    const close = () => {
      if (type !== null && parts.length) spans.push({ type: type, value: parts.join(" ") });
      type = null;
      parts = [];
    };
    for (let i = 0; i < words.length; i++) {
      const tag = tags[i];
      if (tag === "O") close();
      else if (tag.startsWith("B-") || tag.slice(2) !== type) {
        close();
        type = tag.slice(2);
        parts = [words[i]];
      } else parts.push(words[i]);
    }
    close();
    return spans;
  }

  PocketModel.prototype.parse = function (text) {
    const started = typeof performance !== "undefined" ? performance.now() : Date.now();
    const encoded = this.encode(text);
    if (encoded.words.length === 0) return { intent: null, confidence: 0, slots: [], ms: 0 };
    const H = this.config.hidden;
    const hidden = this.forward(encoded.ids);
    const T = this.tensors;

    const intentLogits = linear(hidden.subarray(0, H), 1, H, T["intent_head.weight"], T["intent_head.bias"], this.intents.length);
    softmaxInPlace(intentLogits, 0, intentLogits.length);
    let best = 0;
    for (let i = 1; i < intentLogits.length; i++) if (intentLogits[i] > intentLogits[best]) best = i;
    let second = best === 0 ? 1 : 0;
    for (let i = 0; i < intentLogits.length; i++) if (i !== best && intentLogits[i] > intentLogits[second]) second = i;

    const numTags = this.tags.length;
    const wordTags = encoded.firstPiece.map((tokenIndex) => {
      if (tokenIndex < 0) return "O";
      const logits = linear(hidden.subarray(tokenIndex * H, tokenIndex * H + H), 1, H, T["slot_head.weight"], T["slot_head.bias"], numTags);
      let top = 0;
      for (let i = 1; i < numTags; i++) if (logits[i] > logits[top]) top = i;
      return this.tags[top];
    });

    const ended = typeof performance !== "undefined" ? performance.now() : Date.now();
    return {
      intent: this.intents[best],
      confidence: intentLogits[best],
      runnerUp: this.intents[second],
      runnerUpConfidence: intentLogits[second],
      slots: spansFromTags(encoded.words, wordTags),
      words: encoded.words,
      tags: wordTags,
      ms: ended - started,
    };
  };

  return { PocketModel: PocketModel, basicTokens: basicTokens, wordPiece: wordPiece };
});
