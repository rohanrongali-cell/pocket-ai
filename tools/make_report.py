"""
Build the final deliverables from a finished results folder:
  - export each shipped student to the JS engine format and re-score it WITH THAT ENGINE (dev + test),
    so every Pocket number is what the offline page itself produces
  - pick the "did you mean?" threshold on the dev set and report what it does on the test set
  - bench.json (every number read from the results files), the offline demo page(s), MODEL_CARD.md

  python tools/make_report.py --results <results dir> --student <run> [--tiny <run>] [--plus <run>] --out <dir>
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pocket.common import load_massive, score  # noqa: E402

PRETTY = {
    "HuggingFaceTB/SmolLM2-135M-Instruct": "SmolLM2-135M-Instruct",
    "HuggingFaceTB/SmolLM2-360M-Instruct": "SmolLM2-360M-Instruct",
    "LiquidAI/LFM2-350M": "LFM2-350M",
    "Qwen/Qwen2.5-0.5B-Instruct": "Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen3-0.6B": "Qwen3-0.6B",
    "Qwen/Qwen2.5-1.5B-Instruct": "Qwen2.5-1.5B-Instruct",
}
BASES = {  # name, license
    "google/bert_uncased_L-2_H-128_A-2": ("Google BERT-tiny", "Apache-2.0"),
    "google/bert_uncased_L-4_H-256_A-4": ("Google BERT-mini", "Apache-2.0"),
    "google/bert_uncased_L-4_H-512_A-8": ("Google BERT-small", "Apache-2.0"),
    "FacebookAI/roberta-large": ("RoBERTa-large", "MIT"),
    "google/electra-large-discriminator": ("ELECTRA-large", "Apache-2.0"),
    "microsoft/deberta-v3-large": ("DeBERTa-v3-large", "MIT"),
}
GENERATOR = ("Qwen3-4B-Instruct-2507", "Apache-2.0")
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.925, 0.95, 0.97, 0.98, 0.99)
MAX_ASK_RATE = 0.10  # the demo may ask "did you mean ...?" on at most ~1 in 10 commands (chosen on dev)


def millions(n: int) -> str:
    return f"{n / 1e9:.1f}B" if n >= 1e9 else f"{n / 1e6:.0f}M" if n >= 1e7 else f"{n / 1e6:.1f}M"


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def run_name(path: str) -> str:
    return re.split(r"[\\/]", path.rstrip("\\/"))[-1]  # works for Windows paths recorded on the PC


def js_predict(export_dir: Path, examples) -> tuple[list[dict], str]:
    texts = export_dir / "texts.jsonl"
    texts.write_text("".join(json.dumps({"id": e.id, "text": e.text}) + "\n" for e in examples), encoding="utf-8")
    result = subprocess.run(["node", ROOT / "demo" / "eval_js.js", export_dir / "pocket.json", export_dir / "pocket.bin", texts],
                            capture_output=True, text=True, check=True)
    by_id = {}
    for line in result.stdout.splitlines():
        row = json.loads(line)
        row["slots"] = [tuple(s) for s in row["slots"]]
        by_id[row["id"]] = row
    texts.unlink()
    return [by_id[e.id] for e in examples], result.stderr.strip()


def selective(examples, predictions, threshold: float) -> dict:
    """Answer directly when confidence >= threshold, otherwise ask "did you mean <top-1> or <top-2>?"."""
    n = len(examples)
    answered = [(e, p) for e, p in zip(examples, predictions) if p["confidence"] >= threshold]
    asked = [(e, p) for e, p in zip(examples, predictions) if p["confidence"] < threshold]
    right = sum(p["intent"] == e.intent for e, p in answered)
    offered = right + sum(e.intent in (p["intent"], p["runner_up"]) for e, p in asked)
    return {"threshold": threshold, "answers_directly": len(answered) / n, "right_when_answering": right / max(1, len(answered)),
            "asks": len(asked) / n, "right_action_offered": offered / n}


def describe_teachers(results: Path, teacher_arg: str | None) -> list[dict]:
    teachers = []
    for path in (teacher_arg or "").split(","):
        if not path.strip():
            continue
        name = run_name(path.strip())
        info = {"run": name}
        metrics_file = results / "runs" / name / "metrics.json"
        if metrics_file.exists():
            m = json.loads(metrics_file.read_text())
            info.update(base=m["base"], params=m["params"], dev_em=m["dev_exact_match"], test=m["test"])
        teachers.append(info)
    return teachers


def teacher_summary(teachers: list[dict]) -> str:
    counts: dict[str, int] = {}
    for t in teachers:
        label = BASES.get(t.get("base", ""), (t["run"], ""))[0]
        counts[label] = counts.get(label, 0) + 1
    return ", ".join(f"{n}× {label}" if n > 1 else label for label, n in counts.items())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    parser.add_argument("--student", required=True, help="run name of the main Pocket model (embedded in Pocket.html)")
    parser.add_argument("--tiny", default=None)
    parser.add_argument("--plus", default=None, help="optional bigger student; also gets its own Pocket-plus.html")
    parser.add_argument("--data", default=str(ROOT / "data" / "en-US.jsonl"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--reuse", action="store_true", help="reuse exports + JS predictions already in --out")
    args = parser.parse_args()

    results, out, data = Path(args.results), Path(args.out), Path(args.data)
    out.mkdir(parents=True, exist_ok=True)
    splits = load_massive(data)
    dev, test = splits["dev"], splits["test"]
    status = json.loads((results / "status.json").read_text()) if (results / "status.json").exists() else {}

    shipped = {}
    for label, name in (("Pocket-tiny", args.tiny), ("Pocket", args.student), ("Pocket-plus", args.plus)):
        if not name:
            continue
        run_dir = results / "runs" / name
        metrics = json.loads((run_dir / "metrics.json").read_text())
        export_dir = out / f"export_{name}"
        cache = export_dir / "js_predictions.json"
        if args.reuse and cache.exists():
            cached = json.loads(cache.read_text())
            dev_pred, test_pred, engine = cached["dev"], cached["test"], cached["engine"]
            for row in dev_pred + test_pred:
                row["slots"] = [tuple(x) for x in row["slots"]]
        else:
            subprocess.run([sys.executable, "-m", "pocket.export_js", "--run", run_dir, "--out", export_dir], cwd=ROOT, check=True)
            dev_pred, _ = js_predict(export_dir, dev)
            test_pred, engine = js_predict(export_dir, test)
            cache.write_text(json.dumps({"dev": dev_pred, "test": test_pred, "engine": engine}), encoding="utf-8")
        dev_curve = {t: selective(dev, dev_pred, t) for t in THRESHOLDS}
        allowed = [t for t in THRESHOLDS if dev_curve[t]["asks"] <= MAX_ASK_RATE]
        threshold = max(allowed) if allowed else THRESHOLDS[0]
        shipped[label] = {
            "run": name, "base": metrics["base"], "params": metrics["params"], "args": metrics["args"],
            "pytorch_test": metrics["test"], "js_int8_test": score(test, test_pred), "js_int8_dev": score(dev, dev_pred),
            "engine": engine, "weights_bytes": (export_dir / "pocket.bin").stat().st_size,
            "ask_threshold": threshold,
            "selective_test": [selective(test, test_pred, t) for t in sorted({0.0, 0.9, threshold, 0.99})],
            "teachers": describe_teachers(results, metrics["args"].get("teacher")),
        }
        print(f"{label}: {name}  JS test {shipped[label]['js_int8_test']}  ask below {threshold}", flush=True)

    rows = []
    for label, s in shipped.items():
        rows.append({"name": f"{label} (this project)", "params": millions(s["params"]), "ours": True, "params_raw": s["params"],
                     **{k: s["js_int8_test"][k] for k in ("intent_accuracy", "slot_f1", "exact_match")}})
    baselines = {}
    for file in sorted((results / "baselines").glob("*.json")):
        b = json.loads(file.read_text())
        if b.get("limit") or b["metrics"]["n"] != len(test):
            continue  # only full-test-set runs go in the table
        baselines[b["model"]] = b
        rows.append({"name": PRETTY.get(b["model"], b["model"]), "params": millions(b["params"]), "ours": False,
                     "params_raw": b["params"], **{k: b["metrics"][k] for k in ("intent_accuracy", "slot_f1", "exact_match")}})
    rows.sort(key=lambda r: (not r["ours"], r["params_raw"]))

    main_model = shipped["Pocket"]
    generated = None
    if main_model["args"].get("unlabeled"):
        file = results / run_name(main_model["args"]["unlabeled"])
        count = sum(1 for _ in open(file, encoding="utf-8")) if file.exists() else status.get("generated")
        if main_model["args"].get("unlabeled_limit"):
            count = min(count or main_model["args"]["unlabeled_limit"], main_model["args"]["unlabeled_limit"])
        generated = {"count": count, "stats": status.get("generated_stats")}
    n = len(test)

    def about(model: dict) -> str:
        base_name, base_license = BASES.get(model["base"], (model["base"], "see model page"))
        text = (f"This page runs {base_name} ({base_license}, {model['params'] / 1e6:.1f}M parameters) fine-tuned for intent "
                "detection and slot filling on Amazon's MASSIVE dataset (CC BY 4.0, FitzGerald et al., 2022)")
        teachers = model["teachers"]
        if teachers:
            text += (f", learning from {'a larger teacher model' if len(teachers) == 1 else f'{len(teachers)} larger teacher models'} "
                     f"({teacher_summary(teachers)}; knowledge distillation)")
            if model["args"].get("unlabeled") and generated and generated["count"]:
                text += f" on the training set plus {generated['count']:,} practice commands written by {GENERATOR[0]} and labeled only by the teachers"
        return text + (". Its weights are 8-bit quantized and run on a dependency-free JavaScript engine embedded in this file. "
                       "It understands 60 assistant intents and 55 slot types. It doesn't take actions: the cards above show what an "
                       "assistant would do with its output.")

    def page_bench(label: str) -> dict:
        model = shipped[label]
        return {
            "about": about(model),
            "rows": [{k: v for k, v in r.items() if k != "params_raw"} for r in rows],
            "note": (f"All rows: the full en-US test set ({n:,} commands), scored by the same code. Pocket numbers come from this "
                     "project's own 8-bit JavaScript engine (the one in this page). The general LLMs were not fine-tuned: each got the "
                     "full list of 60 intents and 55 slot types plus 18 worked examples (one per scenario), greedy decoding, lenient "
                     "parsing. Exact match = intent and every slot right."),
            "ask_threshold": model["ask_threshold"],
            "selective": {"rows": model["selective_test"], "note": (
                f"{label} on the same {n:,} test commands. Below {round(100 * model['ask_threshold'])}% confidence the page asks "
                "\"did you mean A or B?\" with its top two guesses instead of acting. The threshold was picked on the separate dev "
                f"set (ask on at most {round(100 * MAX_ASK_RATE)}% of commands). \"Right action offered\" counts a command as handled "
                "if it acted correctly, or asked and the right intent was one of its two options.")},
        }

    bench = page_bench("Pocket")
    (out / "bench.json").write_text(json.dumps(bench, indent=1), encoding="utf-8")
    (out / "shipped.json").write_text(json.dumps({"shipped": shipped, "generated": generated, "baselines": {
        m: {"params": b["params"], **b["metrics"]} for m, b in baselines.items()}}, indent=1), encoding="utf-8")

    for label, filename in (("Pocket", "Pocket.html"), ("Pocket-plus", "Pocket-plus.html")):
        if label in shipped:
            page_bench_file = out / f"bench_{label}.json"
            page_bench_file.write_text(json.dumps(page_bench(label), indent=1), encoding="utf-8")
            subprocess.run([sys.executable, ROOT / "demo" / "build_demo.py", "--export", out / f"export_{shipped[label]['run']}",
                            "--bench", page_bench_file, "--out", out / filename], check=True)
            page_bench_file.unlink()

    used = {t["run"] for t in main_model["teachers"]}
    left_out = []
    for run_dir in sorted((results / "runs").glob("teacher*")):
        if (run_dir / "metrics.json").exists() and run_dir.name not in used and main_model["teachers"]:
            m = json.loads((run_dir / "metrics.json").read_text())
            left_out.append({"run": run_dir.name, "base": m["base"], "dev_em": m["dev_exact_match"]})
    (out / "MODEL_CARD.md").write_text(model_card(shipped, baselines, generated, n, len(dev), status.get("gpu"), left_out),
                                       encoding="utf-8")
    print(json.dumps({k: {"run": v["run"], "js_test": v["js_int8_test"], "ask": v["ask_threshold"]} for k, v in shipped.items()}, indent=1))


def model_card(shipped: dict, baselines: dict, generated: dict | None, n_test: int, n_dev: int, gpu: str | None,
               left_out: list[dict]) -> str:
    main = shipped["Pocket"]
    smallest_llm = min(baselines.values(), key=lambda b: b["params"]) if baselines else None
    lines = ["# Pocket: an offline command parser smaller than the smallest chat LLMs", ""]
    lines += ["Pocket reads a typed (or transcribed) assistant command and returns what the person wants (one of 60 intents) "
              "and the details (55 slot types: times, dates, places, people, songs, devices…). It runs entirely inside one "
              "web page, with no server and no internet connection.", ""]
    lines += ["## Models", "", "| Model | Base | Parameters | Weights (8-bit) | Intent acc. | Slot F1 | Exact match |",
              "|---|---|---|---|---|---|---|"]
    for label, s in shipped.items():
        t = s["js_int8_test"]
        lines.append(f"| {label} | {BASES.get(s['base'], (s['base'],))[0]} | {s['params'] / 1e6:.1f}M | "
                     f"{s['weights_bytes'] / 1e6:.1f} MB | {pct(t['intent_accuracy'])} | {pct(t['slot_f1'])} | {pct(t['exact_match'])} |")
    lines += ["", f"Scores are on the full MASSIVE en-US **test** set ({n_test:,} commands), computed from the output of the "
              "8-bit JavaScript engine that the demo page ships. The PyTorch scores of the same checkpoints are in "
              "`results/shipped.json`. Model selection (epochs, settings, which run to ship) used only the dev set "
              f"({n_dev:,} commands).", ""]
    lines += ["## Comparison with small general-purpose LLMs", "", "| Model | Parameters | Intent acc. | Slot F1 | Exact match |",
              "|---|---|---|---|---|"]
    for label, s in shipped.items():
        t = s["js_int8_test"]
        lines.append(f"| **{label}** | **{s['params'] / 1e6:.1f}M** | **{pct(t['intent_accuracy'])}** | **{pct(t['slot_f1'])}** | "
                     f"**{pct(t['exact_match'])}** |")
    for model, b in sorted(baselines.items(), key=lambda kv: kv[1]["params"]):
        m = b["metrics"]
        lines.append(f"| {PRETTY.get(model, model)} | {millions(b['params'])} | {pct(m['intent_accuracy'])} | "
                     f"{pct(m['slot_f1'])} | {pct(m['exact_match'])} |")
    ours = [s["params"] for s in shipped.values()]
    theirs = [b["params"] for b in baselines.values()] or [0]
    sizes = f"{min(ours) / 1e6:.0f}–{max(ours) / 1e6:.0f}M" if len(ours) > 1 else f"{ours[0] / 1e6:.0f}M"
    lines += ["", "**How the LLMs were tested (read this before quoting the table).** They were *not* fine-tuned. Each got the "
              "full list of 60 intents and 55 slot types plus 18 worked examples (one per scenario) in its prompt, answered with "
              "greedy decoding, and its answer was parsed leniently, then scored by the same code as Pocket. Fine-tuned, those "
              f"models would score far higher. The fair claim is: *for this task, a {sizes} specialist model beats general LLMs "
              f"that are {min(theirs) / max(ours):.0f}–{max(theirs) / min(ours):.0f}× bigger when they're used off the shelf.*", ""]
    sel = main["selective_test"]
    lines += ["## Asking when unsure", "", f"Pocket ({main['params'] / 1e6:.1f}M) on the same test set:", "",
              "| Rule | Answers directly | Right when it answers | Asks \"did you mean A or B?\" | Right action offered |",
              "|---|---|---|---|---|"]
    for row in sel:
        rule = "always answer" if row["threshold"] == 0 else f"ask below {round(100 * row['threshold'])}% confidence"
        if row["threshold"] == main["ask_threshold"]:
            rule += " (demo setting)"
        lines.append(f"| {rule} | {pct(row['answers_directly'])} | {pct(row['right_when_answering'])} | {pct(row['asks'])} | "
                     f"{pct(row['right_action_offered'])} |")
    lines += ["", "The demo threshold was chosen on the dev set. \"Right action offered\" means Pocket acted correctly, or asked "
              "and the right intent was one of its two options.", ""]
    lines += ["## Training", ""]
    a = main["args"]
    lines.append("- **Labeled data:** MASSIVE 1.1 en-US train split (11,514 commands), dev split for model selection.")
    if main["teachers"]:
        several = len(main["teachers"]) > 1
        lines.append(f"- **{'Teachers' if several else 'Teacher'} (knowledge distillation):** {teacher_summary(main['teachers'])}, "
                     f"{'each ' if several else ''}fine-tuned on the same train split. The student matched "
                     f"{'the average of their' if several else 'its'} softened predictions (temperature {a.get('kd_temp')}), "
                     f"mixed with the true labels (weight {a.get('kd_alpha')}).")
        for t in main["teachers"]:
            if "test" in t:
                lines.append(f"  - {t['run']}: {BASES.get(t['base'], (t['base'],))[0]}, {t['params'] / 1e6:.0f}M params, test intent "
                             f"{pct(t['test']['intent_accuracy'])}, exact match {pct(t['test']['exact_match'])}")
        for t in left_out:
            lines.append(f"  - {t['run']} ({BASES.get(t['base'], (t['base'],))[0]}) was trained too but left out of the ensemble: "
                         f"its dev exact match was only {pct(t['dev_em'])} (teachers more than 3 points below the best are dropped).")
    if generated and generated.get("count"):
        st = generated.get("stats") or {}
        lines.append(f"- **Extra practice commands:** {generated['count']:,} unlabeled commands written by {GENERATOR[0]} "
                     f"({GENERATOR[1]}), prompted with training-set examples only, and labeled only by the teachers."
                     + (f" Of the generated lines, {st.get('dropped_exact_massive_sentence', 0):,} were dropped for matching a MASSIVE "
                        f"sentence and {st.get('dropped_near_dev_or_test', 0):,} for being within one word of a dev or test command."
                        if st else " Lines matching any MASSIVE sentence, or within one word of a dev/test command, were dropped."))
    if a.get("augment"):
        lines.append(f"- **Slot swapping:** {a['augment']} extra copies of each training command with slot values replaced "
                     "by other training values of the same type.")
    rates = ", ".join(f"{label} {s['args'].get('lr'):g}" for label, s in shipped.items())
    lines.append(f"- **Recipe:** AdamW (learning rate {rates}), batch {a.get('batch')}, up to {a.get('epochs')} epochs with early "
                 f"stopping on dev exact match (patience {a.get('patience')}), bf16 mixed precision"
                 + (f" on one {gpu.split(',')[0].strip()}." if gpu else "."))
    lines += ["", "## Limitations", "",
              "- English only, and only the 60 MASSIVE intents. Anything else is forced into the nearest intent.",
              "- It understands commands; it doesn't chat, write, do math or answer questions. It can tell that \"what's 12 "
              "times 8\" is a math question so an app can hand it to a calculator.",
              "- Text in, text out. For voice, put an offline speech-to-text model in front of it.",
              "- About 5–6% of MASSIVE test labels are debatable (both Pocket and its far larger teachers confidently give "
              "the same other answer), so no honest model scores near 100% here.", ""]
    lines += ["## Licenses and credit", "",
              "- Code: written for this project.",
              f"- Base models: {', '.join(sorted({f'{BASES[b][0]} ({BASES[b][1]})' for b in {*(m['base'] for m in shipped.values()), *(t.get('base', '') for t in main['teachers'])} if b in BASES}))}.",
              "- Data: MASSIVE (CC BY 4.0): FitzGerald et al., 2022, *MASSIVE: A 1M-Example Multilingual Natural Language "
              "Understanding Dataset with 51 Typologically-Diverse Languages*. Credit is required when you share or sell "
              "anything built on it.",
              *([f"- Practice commands: generated with {GENERATOR[0]} ({GENERATOR[1]})."] if generated and generated.get("count") else []),
              ""]
    lines += ["## Claims you can make (all checkable from this repository)", ""]
    t = main["js_int8_test"]
    lines.append(f"- \"Pocket is {main['params'] / 1e6:.1f}M parameters, {main['weights_bytes'] / 1e6:.1f} MB, and runs fully offline in a browser tab.\"")
    if smallest_llm:
        sm = smallest_llm["metrics"]
        lines.append(f"- \"On Amazon's MASSIVE benchmark it identifies {pct(t['intent_accuracy'])} of commands correctly; "
                     f"{PRETTY.get(smallest_llm['model'], smallest_llm['model'])}, {smallest_llm['params'] / main['params']:.0f}× bigger, "
                     f"gets {pct(sm['intent_accuracy'])} when prompted with the same label list and examples.\"")
    if "Pocket-tiny" in shipped and baselines:
        tiny = shipped["Pocket-tiny"]
        biggest = max(baselines.values(), key=lambda b: b["params"])
        lines.append(f"- \"Pocket-tiny is {tiny['params'] / 1e6:.1f}M parameters ({tiny['weights_bytes'] / 1e6:.1f} MB) and identifies "
                     f"{pct(tiny['js_int8_test']['intent_accuracy'])} of commands; {PRETTY.get(biggest['model'], biggest['model'])}, "
                     f"{biggest['params'] / tiny['params']:.0f}× bigger, gets {pct(biggest['metrics']['intent_accuracy'])} with the same "
                     "label list and examples in its prompt.\"")
    lines.append("- \"It was trained by distillation from larger models on one consumer GPU.\"")
    lines += ["", "Don't claim it was trained from scratch, that it's a chatbot, or that the LLM comparison was against fine-tuned "
              "models.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
