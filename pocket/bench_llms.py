"""
Benchmark general-purpose small LLMs on the same MASSIVE en-US test set.

Each model gets a fair shot: the prompt lists all 60 intents and 55 slot types,
plus 18 worked examples from the training split (one per scenario). Decoding is
greedy, parsing is lenient (case, spacing, quotes, separators), and scoring uses
pocket.common.score - the exact function our tiny model is scored with.

  python -m pocket.bench_llms --model HuggingFaceTB/SmolLM2-135M-Instruct --limit 600
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import random
import re
import time
from collections import OrderedDict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pocket.common import label_sets, load_massive, score

INSTRUCTIONS = """You are the language-understanding module of a voice assistant.
For each user command, output exactly two lines:
intent: <one intent from the list>
slots: <slot_type=value pairs separated by "; ", or "none">

Slot values must be copied word for word from the command.

Intents: {intents}

Slot types: {slots}"""


def format_answer(intent: str, slots: list[tuple[str, str]]) -> str:
    slot_text = "; ".join(f"{t}={v}" for t, v in slots) if slots else "none"
    return f"intent: {intent}\nslots: {slot_text}"


def parse_answer(text: str, intents: set[str], slot_types: set[str]) -> dict:
    intent = ""
    slots: list[tuple[str, str]] = []
    intent_match = re.search(r"intent\s*[:=]\s*([A-Za-z_]+)", text)
    if intent_match:
        intent = intent_match.group(1).strip().lower()
    slot_match = re.search(r"slots\s*[:=]\s*(.*)", text)
    if slot_match:
        body = slot_match.group(1).split("\n")[0].strip()
        if body.lower() not in ("none", "", "[]", "{}"):
            for part in re.split(r"[;,]\s*", body):
                if "=" in part:
                    key, value = part.split("=", 1)
                elif ":" in part:
                    key, value = part.split(":", 1)
                else:
                    continue
                key = key.strip().strip("\"'").lower()
                value = value.strip().strip("\"'").lower()
                if key in slot_types and value:
                    slots.append((key, value))
    return {"intent": intent if intent in intents else intent, "slots": slots}


def pick_shots(train, seed: int = 0, per_scenario: int = 1):
    rng = random.Random(seed)
    by_scenario: "OrderedDict[str, list]" = OrderedDict()
    for example in train:
        scenario = example.intent.split("_")[0]
        by_scenario.setdefault(scenario, []).append(example)
    shots = []
    for scenario, items in by_scenario.items():
        with_slots = [e for e in items if e.slots] or items
        shots.extend(rng.sample(with_slots, min(per_scenario, len(with_slots))))
    return shots


def stratified_subset(test, limit: int, seed: int = 0):
    if limit <= 0 or limit >= len(test):
        return list(test)
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(test)), limit))
    return [test[i] for i in indices]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/1.1/data/en-US.jsonl")
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, default=0, help="random test subset size (0 = full test set)")
    parser.add_argument("--out", default="runs/baselines")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    splits = load_massive(args.data)
    intents, tags = label_sets(splits)
    slot_types = sorted({t[2:] for t in tags if t != "O"})
    shots = pick_shots(splits["train"])
    test = stratified_subset(splits["test"], args.limit)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()
    params = sum(p.numel() for p in model.parameters())

    system = INSTRUCTIONS.format(intents=", ".join(intents), slots=", ".join(slot_types))
    messages = [{"role": "system", "content": system}]
    for shot in shots:
        messages.append({"role": "user", "content": shot.text})
        messages.append({"role": "assistant", "content": format_answer(shot.intent, shot.slots)})

    def prompt_for(text: str) -> str:
        # enable_thinking=False stops reasoning models (e.g. Qwen3) from spending the answer budget thinking;
        # other chat templates ignore it.
        return tokenizer.apply_chat_template(messages + [{"role": "user", "content": text}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=False)

    # The long instruction + examples prefix is identical for every question: run it once and reuse its KV cache.
    probe = prompt_for("PROBE_TEXT")
    prefix_text = probe[: probe.index("PROBE_TEXT")]
    prefix_text = prefix_text[: prefix_text.rstrip().rfind("\n") + 1] if "\n" in prefix_text else prefix_text
    prefix_ids = tokenizer(prefix_text, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    with torch.no_grad():
        prefix_out = model(input_ids=prefix_ids, use_cache=True)
    prefix_cache = getattr(prefix_out, "cache", None) or prefix_out.past_key_values
    # transformers 5.x renamed generate(past_key_values=) to generate(cache=).
    CACHE_KWARG = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    print(f"{args.model}: {params / 1e6:.0f}M params, prompt prefix {prefix_ids.shape[1]} tokens, "
          f"{len(test)} test examples, device={device}", flush=True)

    predictions, raw = [], []
    cache_hits = 0
    started = time.time()
    for i, example in enumerate(test):
        ids = tokenizer(prompt_for(example.text), return_tensors="pt", add_special_tokens=False).input_ids.to(device)
        use_cache = ids.shape[1] > prefix_ids.shape[1] and torch.equal(ids[0, : prefix_ids.shape[1]], prefix_ids[0])
        kwargs = {}
        if use_cache:
            kwargs[CACHE_KWARG] = copy.deepcopy(prefix_cache)
            cache_hits += 1
        with torch.no_grad():
            output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=args.max_new_tokens,
                                    do_sample=False, pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id, **kwargs)
        text = tokenizer.decode(output[0, ids.shape[1]:], skip_special_tokens=True)
        predictions.append(parse_answer(text, set(intents), set(slot_types)))
        raw.append(text)
        if (i + 1) % 50 == 0:
            partial = score(test[: i + 1], predictions)
            rate = (time.time() - started) / (i + 1)
            print(f"  {i + 1}/{len(test)}  intent {partial['intent_accuracy']:.3f}  EM {partial['exact_match']:.3f}  "
                  f"({rate:.2f}s/example)", flush=True)

    metrics = score(test, predictions)
    print(f"RESULT {args.model}: intent {metrics['intent_accuracy']:.4f} slotF1 {metrics['slot_f1']:.4f} "
          f"EM {metrics['exact_match']:.4f} (n={metrics['n']}, prefix cache used {cache_hits}/{len(test)})", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = args.model.replace("/", "__")
    (out / f"{name}.json").write_text(json.dumps({
        "model": args.model, "params": params, "limit": args.limit, "test_ids": [e.id for e in test],
        "metrics": metrics, "shots": [e.id for e in shots], "prompt_example": prompt_for(test[0].text),
    }, indent=1))
    with open(out / f"{name}.predictions.jsonl", "w") as f:
        for example, pred, text in zip(test, predictions, raw):
            f.write(json.dumps({"id": example.id, "text": example.text, "gold_intent": example.intent,
                                "gold_slots": example.slots, "raw": text, **pred}) + "\n")


if __name__ == "__main__":
    main()
