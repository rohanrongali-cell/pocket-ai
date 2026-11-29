// Runs the JavaScript engine over a JSONL of {id, text} and writes predictions,
// so the exact code the offline demo ships can be scored with pocket.common.score.
//   node demo/eval_js.js export/mini/pocket.json export/mini/pocket.bin data/test_texts.jsonl > preds.jsonl
const fs = require("fs");
const path = require("path");
const { PocketModel } = require(path.join(__dirname, "pocket.js"));

const [metaPath, binPath, inputPath] = process.argv.slice(2);
const meta = JSON.parse(fs.readFileSync(metaPath, "utf8"));
const file = fs.readFileSync(binPath);
const buffer = file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength);
const model = new PocketModel(meta, buffer);

let totalMs = 0;
let count = 0;
for (const line of fs.readFileSync(inputPath, "utf8").split("\n")) {
  if (!line.trim()) continue;
  const row = JSON.parse(line);
  const result = model.parse(row.text);
  totalMs += result.ms;
  count += 1;
  process.stdout.write(JSON.stringify({
    id: row.id, intent: result.intent, slots: result.slots.map((s) => [s.type, s.value]),
    confidence: result.confidence, runner_up: result.runnerUp, runner_up_confidence: result.runnerUpConfidence,
  }) + "\n");
}
process.stderr.write(`params ${(model.parameterCount / 1e6).toFixed(2)}M, ${count} examples, mean ${(totalMs / count).toFixed(2)} ms/example\n`);
