"""
Write new, unlabeled assistant commands with a local instruct LLM, for distillation.

The generator only ever sees TRAINING utterances as style examples. Any generated
line that matches a MASSIVE train/dev/test utterance (after normalization) is
dropped, and so is any line within one word of a dev or test utterance (one word
added, removed or changed), so no evaluation sentence can leak into training. The teacher ensemble labels
these lines later; the generator's own idea of the intent is kept for analysis only.

  python -m pocket.generate --model Qwen/Qwen3-4B-Instruct-2507 --prompts-per-intent 50 --out data/generated.jsonl
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pocket.common import load_massive, normalize

PROMPT = """Here are some requests people made to a voice assistant. They are all the same kind of request ({kind}):
{examples}

Write {lines} NEW requests of this same kind. Vary the wording, length and details (names, places, times, songs, foods, devices, apps). Make them sound like real people talking to their assistant. Write in lowercase, without numbering or quotes, one request per line, and nothing else."""

BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")


def one_deletion_variants(words: tuple[str, ...]) -> set[tuple[str, ...]]:
    """The sentence plus every way of deleting one word. Two sentences share a variant if
    they are equal or one word apart (added, removed or changed), and a few that are two apart."""
    return {words} | {words[:i] + words[i + 1 :] for i in range(len(words))}


def generate_batch(model, tokenizer, prompts: list[str], args, device) -> list[str] | None:
    """Sampled completions for a batch of prompts, or None if the GPU ran out of memory."""
    out_of_memory = False
    try:
        batch = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.no_grad():
            output = model.generate(**batch, max_new_tokens=args.max_new_tokens, do_sample=True,
                                    temperature=args.temperature, top_p=0.95, pad_token_id=tokenizer.pad_token_id)
        return tokenizer.batch_decode(output[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
    except torch.cuda.OutOfMemoryError:
        out_of_memory = True
    if out_of_memory:  # outside the except block, so the failed batch's tensors can actually be freed
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return None


META = re.compile(r"^(here are|here's|here is|sure|certainly|okay,? here|of course)\b")


def clean(line: str) -> str:
    """Strip list markers, markdown, quotes and end punctuation; '' for lines that aren't commands."""
    line = line.strip()
    for _ in range(4):  # these can nest in any order: **1. "play jazz."**
        before = line
        line = re.sub(r"^#+\s*", "", line)
        line = BULLET.sub("", line).strip()
        line = line.strip("*_").strip()
        line = line.strip("\"'`[](){}<>").strip()
        line = re.sub(r"[.!?]+$", "", line).strip()
        if line == before:
            break
    line = normalize(line)
    if META.match(line) or any(mark in line for mark in ('"', "*", "#", "...", "…")):
        return ""
    return line


def key(text: str) -> str:
    """Comparison form: lowercase words only (punctuation ignored), so 'hey, play jazz' == 'hey play jazz'."""
    return " ".join(re.sub(r"[^\w\s']", " ", text.lower()).split())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/1.1/data/en-US.jsonl")
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--prompts-per-intent", type=int, default=50)
    parser.add_argument("--lines", type=int, default=20)
    parser.add_argument("--shots", type=int, default=6)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=420)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data/generated.jsonl")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    splits = load_massive(args.data)
    by_intent: dict[str, list[str]] = {}
    for example in splits["train"]:
        by_intent.setdefault(example.intent, []).append(example.text)
    blocked = {key(e.text) for part in splits.values() for e in part}  # never emit a dataset sentence
    held_out = set()  # ...nor anything within one word of an evaluation sentence
    for part in ("dev", "test"):
        for example in splits[part]:
            held_out |= one_deletion_variants(tuple(key(example.text).split()))

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()

    jobs = []
    for intent, texts in sorted(by_intent.items()):
        for _ in range(args.prompts_per_intent):
            shots = rng.sample(texts, min(args.shots, len(texts)))
            content = PROMPT.format(kind=intent.replace("_", " "), examples="\n".join(f"- {t}" for t in shots), lines=args.lines)
            prompt = tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False)
            jobs.append((intent, prompt))
    rng.shuffle(jobs)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    kept = dropped_dataset = dropped_near = dropped_dup = dropped_shape = 0
    started = time.time()
    batch_size = args.batch
    start = 0
    with open(out, "w", encoding="utf-8") as f:
        while start < len(jobs):
            chunk = jobs[start : start + batch_size]
            texts = generate_batch(model, tokenizer, [p for _, p in chunk], args, device)
            if texts is None:
                if batch_size == 1:
                    raise RuntimeError("out of GPU memory even with one prompt at a time")
                batch_size = max(1, batch_size // 2)
                print(f"  out of GPU memory; retrying with batches of {batch_size}", flush=True)
                continue
            for (intent, _), text in zip(chunk, texts):
                for raw in text.split("\n"):
                    line = clean(raw)
                    words = line.split()
                    if not (2 <= len(words) <= 30) or ":" in line or len(line) > 200:
                        dropped_shape += 1
                        continue
                    k = key(line)
                    if k in blocked:
                        dropped_dataset += 1
                        continue
                    if one_deletion_variants(tuple(k.split())) & held_out:
                        dropped_near += 1
                        continue
                    if k in seen:
                        dropped_dup += 1
                        continue
                    seen.add(k)
                    kept += 1
                    f.write(json.dumps({"text": line, "source_intent": intent}) + "\n")
            f.flush()
            start += len(chunk)
            rate = (time.time() - started) / start
            print(f"  {start}/{len(jobs)} prompts, {kept} commands kept ({rate:.2f}s/prompt, "
                  f"~{rate * (len(jobs) - start) / 60:.0f} min left)", flush=True)
    stats = {"kept": kept, "dropped_exact_massive_sentence": dropped_dataset, "dropped_near_dev_or_test": dropped_near,
             "dropped_duplicate": dropped_dup, "dropped_malformed": dropped_shape, "prompts": len(jobs),
             "generator": args.model, "minutes": round((time.time() - started) / 60, 1)}
    out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(f"DONE kept {kept} | dropped: {dropped_dataset} matched a MASSIVE sentence, {dropped_near} within one word "
          f"of a dev/test sentence, {dropped_dup} duplicates, {dropped_shape} malformed", flush=True)


if __name__ == "__main__":
    main()
