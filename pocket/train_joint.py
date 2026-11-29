"""
Fine-tune a small encoder for joint intent detection + slot filling on MASSIVE en-US.

  python -m pocket.train_joint --base google/bert_uncased_L-4_H-256_A-4 --out runs/mini
  python -m pocket.train_joint --base FacebookAI/roberta-large --out runs/teacher --lr 2e-5
  python -m pocket.train_joint --base google/bert_uncased_L-4_H-256_A-4 --teacher runs/teacher --out runs/distilled

Options:
  --augment N   adds N slot-swapped copies of every slot-bearing training sentence
                (new copies every epoch; with --static-augment, made once so teacher targets can be cached)
                (new values come only from the TRAINING split), redrawn every epoch.
  --teacher D   knowledge distillation: also match the soft predictions of the trained
                model in run directory D (intent distribution + per-word slot distributions).

Picks the epoch with the best dev exact-match, then scores that checkpoint on the
test set once. Writes model.safetensors, tokenizer, config.json, labels.json,
metrics.json and test_predictions.jsonl to --out.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from pocket.common import Example, label_sets, load_massive, score, spans_from_tags

PREFIX_SPACE_MODELS = ("roberta", "deberta", "deberta-v2", "gpt2", "longformer", "bart")


def load_tokenizer(name_or_path: str):
    model_type = AutoConfig.from_pretrained(name_or_path).model_type
    if model_type in PREFIX_SPACE_MODELS:
        return AutoTokenizer.from_pretrained(name_or_path, add_prefix_space=True)
    return AutoTokenizer.from_pretrained(name_or_path)


class JointModel(nn.Module):
    def __init__(self, base: str, num_intents: int, num_tags: int, dropout: float = 0.1, pretrained: bool = True):
        super().__init__()
        kwargs = {"add_pooling_layer": False}  # BERT/RoBERTa pooler is unused here
        try:
            if pretrained:
                self.encoder = AutoModel.from_pretrained(base, **kwargs)
            else:  # architecture only; weights come from load_state_dict
                self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(base), **kwargs)
        except TypeError:  # architectures without a pooler option
            config = AutoConfig.from_pretrained(base)
            self.encoder = AutoModel.from_pretrained(base) if pretrained else AutoModel.from_config(config)
        # transformers 5 loads weights in the checkpoint's own dtype (DeBERTa-v3 ships fp16); train in fp32
        # (bf16 autocast on the GPU does the fast math) so the optimizer's updates aren't lost to rounding.
        self.encoder = self.encoder.float()
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.intent_head = nn.Linear(hidden, num_intents)
        self.slot_head = nn.Linear(hidden, num_tags)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        states = self.dropout(self.encoder(**kwargs).last_hidden_state)
        return self.intent_head(states[:, 0]), self.slot_head(states)


def load_trained(run_dir: str | Path, device: str):
    run = Path(run_dir)
    labels = json.loads((run / "labels.json").read_text())
    model = JointModel(str(run), len(labels["intents"]), len(labels["tags"]), pretrained=False)
    state = {k: v for k, v in load_file(str(run / "model.safetensors")).items() if not k.startswith("encoder.pooler.")}
    model.load_state_dict(state)
    return model.to(device).eval(), load_tokenizer(str(run)), labels


def build_slot_bank(train: list[Example]) -> dict[str, list[list[str]]]:
    """Every slot value seen in the TRAINING split, by slot type (as word lists)."""
    bank: dict[str, set[tuple[str, ...]]] = {}
    for example in train:
        current: list[str] = []
        current_type = None
        for word, tag in list(zip(example.words, example.tags)) + [("", "O")]:
            if tag.startswith("B-") or tag == "O" or (tag.startswith("I-") and tag[2:] != current_type):
                if current_type is not None and current:
                    bank.setdefault(current_type, set()).add(tuple(current))
                current, current_type = ([word], tag[2:]) if tag != "O" else ([], None)
            else:
                current.append(word)
    return {slot: [list(v) for v in sorted(values)] for slot, values in bank.items()}


def augment(example: Example, bank: dict[str, list[list[str]]], rng: random.Random, swap_prob: float = 0.7,
            copy: int = 0) -> Example:
    """Swap each slot value for another training value of the same type (labels stay exact)."""
    words: list[str] = []
    tags: list[str] = []
    i = 0
    while i < len(example.words):
        tag = example.tags[i]
        if tag == "O":
            words.append(example.words[i])
            tags.append("O")
            i += 1
            continue
        slot = tag[2:]
        j = i + 1
        while j < len(example.words) and example.tags[j] == f"I-{slot}":
            j += 1
        value = example.words[i:j]
        if slot in bank and len(bank[slot]) > 1 and rng.random() < swap_prob:
            value = rng.choice(bank[slot])
        words.extend(value)
        tags.extend([f"B-{slot}"] + [f"I-{slot}"] * (len(value) - 1))
        i = j
    return Example(id=f"{example.id}+aug{copy}", text=" ".join(words), words=words, tags=tags, intent=example.intent)


def encode(examples: list[Example], tokenizer, intent_ids, tag_ids, max_len: int):
    batch = tokenizer([e.words for e in examples], is_split_into_words=True, truncation=True,
                      max_length=max_len, padding=True, return_tensors="pt")
    slot_labels = torch.full(batch["input_ids"].shape, -100, dtype=torch.long)
    first_subword = []  # per example: token index of each word's first sub-token (or -1 if truncated)
    for i, example in enumerate(examples):
        word_ids = batch.word_ids(i)
        firsts = [-1] * len(example.words)
        previous = None
        for token_index, word_index in enumerate(word_ids):
            if word_index is not None and word_index != previous:
                firsts[word_index] = token_index
                if example.intent:  # unlabeled examples (intent "") get no hard slot labels
                    slot_labels[i, token_index] = tag_ids[example.tags[word_index]]
            previous = word_index
        first_subword.append(firsts)
    intents = torch.tensor([intent_ids[e.intent] if e.intent else -100 for e in examples])
    return batch, intents, slot_labels, first_subword


def word_index(first_subword: list[list[int]], device: str):
    """[B, W] token index of each word (0 where missing) and a [B, W] validity mask."""
    width = max(len(f) for f in first_subword)
    index = torch.zeros(len(first_subword), width, dtype=torch.long)
    mask = torch.zeros(len(first_subword), width, dtype=torch.bool)
    for i, firsts in enumerate(first_subword):
        for w, t in enumerate(firsts):
            if t >= 0:
                index[i, w] = t
                mask[i, w] = True
    return index.to(device), mask.to(device)


def gather_words(token_logits: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    return token_logits.gather(1, index.unsqueeze(-1).expand(-1, -1, token_logits.size(-1)))


@torch.no_grad()
def teacher_targets(teachers, chunk, intent_ids, tag_ids, max_len, temperature, device):
    """Average of the teachers' softened distributions: intent [B, I], per-word slots [B, W, C], word mask [B, W]."""
    intent_probs = slot_probs = mask = None
    for teacher, teacher_tokenizer in teachers:
        batch, _, _, firsts = encode(chunk, teacher_tokenizer, intent_ids, tag_ids, max_len)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            t_intent, t_slot = teacher(**batch)
        index, word_mask = word_index(firsts, device)
        pi = F.softmax(t_intent.float() / temperature, -1)
        ps = F.softmax(gather_words(t_slot.float(), index) / temperature, -1)
        intent_probs = pi if intent_probs is None else intent_probs + pi
        slot_probs = ps if slot_probs is None else slot_probs + ps
        mask = word_mask if mask is None else mask & word_mask
    return intent_probs / len(teachers), slot_probs / len(teachers), mask


@torch.no_grad()
def predict(model, examples, tokenizer, intents, tags, max_len, batch_size=128):
    model.eval()
    device = next(model.parameters()).device
    intent_ids = {name: i for i, name in enumerate(intents)}
    tag_ids = {name: i for i, name in enumerate(tags)}
    predictions = []
    for start in range(0, len(examples), batch_size):
        chunk = examples[start : start + batch_size]
        batch, _, _, firsts = encode(chunk, tokenizer, intent_ids, tag_ids, max_len)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            intent_logits, slot_logits = model(**batch)
        top = intent_logits.float().softmax(-1).topk(min(2, len(intents)), dim=-1)
        top_p, top_i = top.values.tolist(), top.indices.tolist()
        slot_pred = slot_logits.float().argmax(-1).tolist()
        for i, example in enumerate(chunk):
            word_tags = [tags[slot_pred[i][t]] if t >= 0 else "O" for t in firsts[i]]
            predictions.append({
                "intent": intents[top_i[i][0]],
                "slots": spans_from_tags(example.words, word_tags),
                "confidence": round(top_p[i][0], 5),
                "runner_up": intents[top_i[i][-1]],
                "runner_up_confidence": round(top_p[i][-1], 5),
            })
    return predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/1.1/data/en-US.jsonl")
    parser.add_argument("--base", default="google/bert_uncased_L-4_H-256_A-4")
    parser.add_argument("--out", default="runs/mini")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--augment", type=int, default=0)
    parser.add_argument("--static-augment", action="store_true",
                        help="make the augmented copies once (not every epoch) so teacher targets can be cached")
    parser.add_argument("--teacher", default=None, help="run dir(s) of trained teachers, comma-separated (ensemble)")
    parser.add_argument("--unlabeled", default=None, help="JSONL of {text} commands; labelled only by the teachers")
    parser.add_argument("--unlabeled-limit", type=int, default=0)
    parser.add_argument("--kd-alpha", type=float, default=0.3, help="weight of the hard-label loss when distilling")
    parser.add_argument("--kd-temp", type=float, default=2.0)
    parser.add_argument("--limit-train", type=int, default=0, help="smoke tests only")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda"

    splits = load_massive(args.data)
    if args.limit_train:
        splits["train"] = splits["train"][: args.limit_train]
        splits["dev"] = splits["dev"][: max(50, args.limit_train // 4)]
        splits["test"] = splits["test"][: max(50, args.limit_train // 4)]
    intents, tags = label_sets(load_massive(args.data))
    intent_ids = {name: i for i, name in enumerate(intents)}
    tag_ids = {name: i for i, name in enumerate(tags)}

    tokenizer = load_tokenizer(args.base)
    model = JointModel(args.base, len(intents), len(tags)).to(device)
    params = sum(p.numel() for p in model.parameters())
    teachers = []
    for teacher_dir in (args.teacher.split(",") if args.teacher else []):
        teacher, teacher_tokenizer, teacher_labels = load_trained(teacher_dir.strip(), device)
        assert teacher_labels["intents"] == intents and teacher_labels["tags"] == tags, "teacher label set differs"
        teachers.append((teacher, teacher_tokenizer))
    unlabeled: list[Example] = []
    if args.unlabeled:
        assert teachers, "--unlabeled needs --teacher to label it"
        with open(args.unlabeled, encoding="utf-8") as f:
            for i, line in enumerate(f):
                text = json.loads(line)["text"]
                words = text.split()
                unlabeled.append(Example(id=f"u{i}", text=text, words=words, tags=["O"] * len(words), intent=""))
                if args.unlabeled_limit and len(unlabeled) >= args.unlabeled_limit:
                    break
    print(f"base={args.base} params={params / 1e6:.2f}M device={device} teachers={len(teachers)} "
          f"unlabeled={len(unlabeled)} augment={args.augment}{' (static)' if args.static_augment else ''}", flush=True)

    original_train = splits["train"]
    bank = build_slot_bank(original_train)
    with_slots = [e for e in original_train if any(t != "O" for t in e.tags)]
    rng = random.Random(args.seed)

    def epoch_data() -> list[Example]:
        return original_train + [augment(e, bank, rng, copy=k) for k in range(args.augment) for e in with_slots] + unlabeled

    train = epoch_data()

    # When the inputs never change (no augmentation, or fixed augmented copies), run the teachers once
    # and cache their soft targets; the teachers then leave the GPU.
    distill = bool(teachers)
    cache: dict[str, tuple] = {}
    if distill and (not args.augment or args.static_augment):
        started = time.time()
        for start in range(0, len(train), 256):
            chunk = train[start : start + 256]
            pi, ps, pm = teacher_targets(teachers, chunk, intent_ids, tag_ids, args.max_len, args.kd_temp, device)
            for i, example in enumerate(chunk):
                n = len(example.words)
                cache[example.id] = (pi[i].half().cpu(), ps[i, :n].half().cpu(), pm[i, :n].cpu())
        assert len(cache) == len(train), "duplicate example ids would mix up cached teacher targets"
        print(f"cached teacher targets for {len(cache)} examples in {time.time() - started:.0f}s", flush=True)
        teachers.clear()
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    def soft_targets(chunk):
        if not cache:
            return teacher_targets(teachers, chunk, intent_ids, tag_ids, args.max_len, args.kd_temp, device)
        width = max(len(e.words) for e in chunk)
        intent_probs = torch.stack([cache[e.id][0] for e in chunk]).float()
        slot_probs = torch.zeros(len(chunk), width, len(tags))
        mask = torch.zeros(len(chunk), width, dtype=torch.bool)
        for i, example in enumerate(chunk):
            _, ps, pm = cache[example.id]
            slot_probs[i, : ps.shape[0]] = ps.float()
            mask[i, : pm.shape[0]] = pm
        return intent_probs.to(device), slot_probs.to(device), mask.to(device)
    steps_per_epoch = math.ceil(len(train) / args.batch)
    total_steps = steps_per_epoch * args.epochs
    warmup = int(0.06 * total_steps)
    no_decay = ("bias", "LayerNorm.weight", "layer_norm", "norm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)], "weight_decay": 0.01},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(groups, lr=args.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / max(1, warmup)) * max(0.0, (total_steps - step) / max(1, total_steps - warmup))
    )
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    T = args.kd_temp

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best_em, best_epoch, bad_epochs = -1.0, -1, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.augment and not args.static_augment and epoch > 1:
            train = epoch_data()
        order = list(range(len(train)))
        random.shuffle(order)
        started = time.time()
        total_loss = 0.0
        for start in range(0, len(order), args.batch):
            chunk = [train[i] for i in order[start : start + args.batch]]
            batch, intent_labels, slot_labels, firsts = encode(chunk, tokenizer, intent_ids, tag_ids, args.max_len)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=use_bf16):
                intent_logits, slot_logits = model(**batch)
            intent_logits, slot_logits = intent_logits.float(), slot_logits.float()
            intent_labels, slot_labels = intent_labels.to(device), slot_labels.to(device)
            hard = intent_logits.new_zeros(())
            if (intent_labels != -100).any():  # a batch can be all unlabeled; CE over zero targets is NaN
                hard = hard + loss_fn(intent_logits, intent_labels)
            if (slot_labels != -100).any():
                hard = hard + loss_fn(slot_logits.reshape(-1, slot_logits.size(-1)), slot_labels.reshape(-1))
            if not distill:
                loss = hard
            else:
                t_intent_probs, t_slot_probs, t_mask = soft_targets(chunk)
                s_index, s_mask = word_index(firsts, device)
                mask = (s_mask & t_mask).float()
                kd_intent = F.kl_div(F.log_softmax(intent_logits / T, -1), t_intent_probs, reduction="batchmean") * T * T
                per_word = F.kl_div(F.log_softmax(gather_words(slot_logits, s_index) / T, -1), t_slot_probs,
                                    reduction="none").sum(-1)
                kd_slot = (per_word * mask).sum() / mask.sum().clamp(min=1) * T * T
                loss = args.kd_alpha * hard + (1 - args.kd_alpha) * (kd_intent + kd_slot)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item() * len(chunk)

        dev_metrics = score(splits["dev"], predict(model, splits["dev"], tokenizer, intents, tags, args.max_len))
        history.append({"epoch": epoch, "loss": total_loss / len(train), **{f"dev_{k}": v for k, v in dev_metrics.items()}})
        print(f"epoch {epoch:2d} loss {total_loss / len(train):.4f} dev intent {dev_metrics['intent_accuracy']:.4f} "
              f"slotF1 {dev_metrics['slot_f1']:.4f} EM {dev_metrics['exact_match']:.4f} ({time.time() - started:.0f}s)", flush=True)
        if dev_metrics["exact_match"] > best_em:
            best_em, best_epoch, bad_epochs = dev_metrics["exact_match"], epoch, 0
            save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, str(out / "model.safetensors"))
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"early stop: no dev improvement for {args.patience} epochs", flush=True)
                break

    model.load_state_dict(load_file(str(out / "model.safetensors")))
    test_predictions = predict(model, splits["test"], tokenizer, intents, tags, args.max_len)
    test_metrics = score(splits["test"], test_predictions)
    print(f"BEST epoch {best_epoch} dev EM {best_em:.4f} | TEST intent {test_metrics['intent_accuracy']:.4f} "
          f"slotF1 {test_metrics['slot_f1']:.4f} EM {test_metrics['exact_match']:.4f}", flush=True)

    tokenizer.save_pretrained(out)
    model.encoder.config.save_pretrained(out)
    (out / "labels.json").write_text(json.dumps({"intents": intents, "tags": tags}, indent=1))
    (out / "metrics.json").write_text(json.dumps({
        "base": args.base, "params": params, "best_epoch": best_epoch, "dev_exact_match": best_em,
        "test": test_metrics, "history": history, "args": vars(args),
    }, indent=1))
    with open(out / "test_predictions.jsonl", "w", encoding="utf-8") as f:
        for example, pred in zip(splits["test"], test_predictions):
            f.write(json.dumps({"id": example.id, "text": example.text, "gold_intent": example.intent,
                                "gold_slots": example.slots, **pred}) + "\n")


if __name__ == "__main__":
    main()
