"""
Score a trained run directory on a MASSIVE split, or score a predictions file
produced elsewhere (e.g. by the JavaScript engine) with the same scorer.

  python -m pocket.evaluate --run runs/mini --split test
  python -m pocket.evaluate --predictions preds.jsonl --split test
"""

from __future__ import annotations

import argparse
import json

from pocket.common import load_massive, score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/1.1/data/en-US.jsonl")
    parser.add_argument("--split", default="test")
    parser.add_argument("--run", help="run directory with model.safetensors, config.json, vocab.txt, labels.json")
    parser.add_argument("--predictions", help="JSONL with id, intent, slots")
    parser.add_argument("--dump", help="write this run's predictions as JSONL")
    args = parser.parse_args()

    examples = load_massive(args.data)[args.split]
    if args.predictions:
        by_id = {}
        for line in open(args.predictions, encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                by_id[row["id"]] = {"intent": row["intent"], "slots": [tuple(s) for s in row["slots"]]}
        predictions = [by_id[e.id] for e in examples]
    else:
        import torch

        from pocket.train_joint import load_trained, predict

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, tokenizer, labels = load_trained(args.run, device)
        predictions = predict(model, examples, tokenizer, labels["intents"], labels["tags"], max_len=64)
        if args.dump:
            with open(args.dump, "w", encoding="utf-8") as f:
                for e, p in zip(examples, predictions):
                    f.write(json.dumps({"id": e.id, **p}) + "\n")
    print(json.dumps(score(examples, predictions)))


if __name__ == "__main__":
    main()
