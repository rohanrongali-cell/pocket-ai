"""
Export a trained Pocket model for the pure-JavaScript engine (demo/pocket.js).

Matrices are quantized to int8 with one float32 scale per output row (embeddings:
one per token). Vectors (biases, LayerNorm) stay float32. Output:
  <out>/pocket.bin   tensor data
  <out>/pocket.json  config, tensor index, labels, vocab

  python -m pocket.export_js --run runs/mini --out export/mini
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

SKIP = ("encoder.pooler.",)  # unused by the joint model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--float", action="store_true", help="store matrices as float32 (no quantization)")
    args = parser.parse_args()

    run = Path(args.run)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    state = load_file(str(run / "model.safetensors"))
    config = json.loads((run / "config.json").read_text())
    labels = json.loads((run / "labels.json").read_text())
    if (run / "vocab.txt").exists():
        vocab = (run / "vocab.txt").read_text(encoding="utf-8").split("\n")
        if vocab and vocab[-1] == "":
            vocab.pop()
    else:  # transformers 5 saves only tokenizer.json
        tokenizer = json.loads((run / "tokenizer.json").read_text(encoding="utf-8"))
        assert tokenizer["model"]["type"] == "WordPiece", tokenizer["model"]["type"]
        by_id = {i: t for t, i in tokenizer["model"]["vocab"].items()}
        vocab = [by_id[i] for i in range(len(by_id))]

    blob = bytearray()
    index = {}

    def align(n: int = 4):
        while len(blob) % n:
            blob.append(0)

    quantization_error = []
    for name, tensor in state.items():
        if name.startswith(SKIP):
            continue
        array = tensor.astype(np.float32)
        entry = {"shape": list(array.shape)}
        if array.ndim == 2 and not args.float:
            scale = np.abs(array).max(axis=1) / 127.0
            scale[scale == 0] = 1.0
            q = np.clip(np.round(array / scale[:, None]), -127, 127).astype(np.int8)
            quantization_error.append(float(np.abs(q * scale[:, None] - array).max()))
            align()
            entry.update(dtype="int8", offset=len(blob))
            blob += q.tobytes()
            align()
            entry["scale_offset"] = len(blob)
            blob += scale.astype(np.float32).tobytes()
        else:
            align()
            entry.update(dtype="f32", offset=len(blob))
            blob += array.tobytes()
        index[name] = entry

    meta = {
        "format": "pocket-1",
        "config": {
            "hidden": config["hidden_size"],
            "layers": config["num_hidden_layers"],
            "heads": config["num_attention_heads"],
            "intermediate": config["intermediate_size"],
            "max_positions": config["max_position_embeddings"],
            "layer_norm_eps": config.get("layer_norm_eps", 1e-12),
            "max_len": 64,
        },
        "tensors": index,
        "intents": labels["intents"],
        "tags": labels["tags"],
        "vocab": vocab,
    }
    (out / "pocket.bin").write_bytes(bytes(blob))
    (out / "pocket.json").write_text(json.dumps(meta, separators=(",", ":")))
    params = sum(int(np.prod(e["shape"])) for e in index.values())
    worst = max(quantization_error) if quantization_error else 0.0
    print(f"exported {len(index)} tensors, {params / 1e6:.2f}M params, weights {len(blob) / 1e6:.1f} MB, "
          f"max abs quantization error {worst:.5f}")


if __name__ == "__main__":
    main()
