"""
Shared data handling and scoring for Pocket.

Every model in the benchmark - our tiny model and the general-purpose LLM
baselines - is scored by `score()` below, on the same gold labels, so the
comparison is apples to apples.

Task (Amazon MASSIVE, en-US): turn an assistant command into
  intent  e.g. alarm_set
  slots   e.g. {(time, "five am"), (date, "this week")}
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

SLOT_RE = re.compile(r"\[(\w+) : ([^\]]*)\]")


@dataclass
class Example:
    id: str
    text: str
    words: list[str]
    tags: list[str]  # BIO, one per word
    intent: str
    slots: list[tuple[str, str]] = field(default_factory=list)  # (type, value)


def normalize(value: str) -> str:
    return " ".join(value.lower().split())


def parse_annotation(annot: str) -> tuple[list[str], list[str]]:
    """'wake me up at [time : five am]' -> words + BIO tags (whitespace words)."""
    words: list[str] = []
    tags: list[str] = []
    pos = 0
    for match in SLOT_RE.finditer(annot):
        for word in annot[pos : match.start()].split():
            words.append(word)
            tags.append("O")
        slot, value = match.group(1), match.group(2)
        for i, word in enumerate(value.split()):
            words.append(word)
            tags.append(("B-" if i == 0 else "I-") + slot)
        pos = match.end()
    for word in annot[pos:].split():
        words.append(word)
        tags.append("O")
    return words, tags


def spans_from_tags(words: list[str], tags: list[str]) -> list[tuple[str, str]]:
    """BIO tags -> [(slot_type, value)]. A stray I- starts a new span (lenient decoding)."""
    spans: list[tuple[str, str]] = []
    current_type: str | None = None
    current_words: list[str] = []

    def close():
        nonlocal current_type, current_words
        if current_type is not None and current_words:
            spans.append((current_type, normalize(" ".join(current_words))))
        current_type, current_words = None, []

    for word, tag in zip(words, tags):
        if tag == "O":
            close()
        elif tag.startswith("B-") or (tag.startswith("I-") and tag[2:] != current_type):
            close()
            current_type, current_words = tag[2:], [word]
        else:
            current_words.append(word)
    close()
    return spans


def load_massive(path: str | Path) -> dict[str, list[Example]]:
    splits: dict[str, list[Example]] = {"train": [], "dev": [], "test": []}
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            words, tags = parse_annotation(row["annot_utt"])
            example = Example(
                id=row["id"],
                text=row["utt"],
                words=words,
                tags=tags,
                intent=row["intent"],
                slots=spans_from_tags(words, tags),
            )
            splits[row["partition"]].append(example)
    return splits


def label_sets(splits: dict[str, list[Example]]) -> tuple[list[str], list[str]]:
    """Fixed label inventory (MASSIVE defines 60 intents and 55 slot types)."""
    intents = sorted({e.intent for part in splits.values() for e in part})
    slot_types = sorted({t[2:] for part in splits.values() for e in part for t in e.tags if t != "O"})
    tags = ["O"] + [f"{p}-{s}" for s in slot_types for p in ("B", "I")]
    return intents, tags


def score(gold: list[Example], predictions: list[dict]) -> dict:
    """
    predictions[i] = {"intent": str, "slots": [(type, value), ...]} for gold[i].
    Slots compare as (type, normalized value) multisets, so models that write
    their answers as text (LLMs) and models that tag words are scored the same way.
    """
    assert len(gold) == len(predictions)
    intent_hits = exact = 0
    tp = fp = fn = 0
    for g, p in zip(gold, predictions):
        intent_ok = p.get("intent") == g.intent
        intent_hits += intent_ok
        gold_slots = sorted((t, normalize(v)) for t, v in g.slots)
        pred_slots = sorted((t, normalize(v)) for t, v in p.get("slots", []))
        remaining = list(gold_slots)
        matched = 0
        for slot in pred_slots:
            if slot in remaining:
                remaining.remove(slot)
                matched += 1
        tp += matched
        fp += len(pred_slots) - matched
        fn += len(gold_slots) - matched
        exact += intent_ok and pred_slots == gold_slots
    n = len(gold)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": n,
        "intent_accuracy": intent_hits / n,
        "slot_f1": f1,
        "exact_match": exact / n,
    }
