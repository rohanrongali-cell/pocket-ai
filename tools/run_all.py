"""
Pocket AI: the full training + benchmark pipeline for a Windows PC with an NVIDIA GPU.
RUN_ME.bat starts this. Safe to re-run: finished stages are skipped.

Progress goes to results/status.json; everything printed also goes to results/log.txt.

Stages
  setup      install CUDA PyTorch (CUDA 13.0 on driver >= 580, else 12.8) + transformers
  sweep      train the 11M student a few ways, keep the best on dev
  teacher    fine-tune RoBERTa-large (355M) as the teacher
  distill    train the 11M student to match the teacher (knowledge distillation)
  tiny       a 4.4M "Pocket-tiny" student, distilled the same way
  setup_v3   sentencepiece (DeBERTa-v3's tokenizer)
  teachers_v3  RoBERTa-large x2 more seeds, ELECTRA-large, DeBERTa-v3-large -> a 5-teacher ensemble
  generate_v3  Qwen3-4B-Instruct writes ~50k new practice commands (none within one word of a dev/test command)
  kd_v3      4.4M / 11M / 29M students learn from the ensemble on train + generated commands (+ slot swaps)
  baselines  six general-purpose small LLMs on the full test set, same scorer
  summary_v3 results/summary.json (best run of each size, chosen on dev)
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SMOKE = "--smoke" in sys.argv
RESULTS = ROOT / ("results_smoke" if SMOKE else "results")
RUNS = RESULTS / "runs"
LOG = RESULTS / "log.txt"
STATUS = RESULTS / "status.json"
DATA = ROOT / "data" / "en-US.jsonl"
PY = sys.executable

STUDENT = "google/bert_uncased_L-4_H-256_A-4"   # 11.2M params (Google BERT-mini, Apache-2.0)
TINY = "google/bert_uncased_L-2_H-128_A-2"      # 4.4M params (Google BERT-tiny, Apache-2.0)
TEACHER = STUDENT if SMOKE else "FacebookAI/roberta-large"
SMALL = "google/bert_uncased_L-4_H-512_A-8"     # 28.8M params (Google BERT-small, Apache-2.0)
# Extra teachers with different architectures make the ensemble more diverse (and so more accurate).
ELECTRA = "google/electra-small-discriminator" if SMOKE else "google/electra-large-discriminator"  # 335M, Apache-2.0
DEBERTA = "microsoft/deberta-v3-xsmall" if SMOKE else "microsoft/deberta-v3-large"                # 435M, MIT
GENERATOR = "HuggingFaceTB/SmolLM2-135M-Instruct" if SMOKE else "Qwen/Qwen3-4B-Instruct-2507"  # Apache-2.0
GENERATED = RESULTS / "generated.jsonl"
BASELINES = ["HuggingFaceTB/SmolLM2-135M-Instruct"] if SMOKE else [
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "LiquidAI/LFM2-350M",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen2.5-1.5B-Instruct",
]
SWEEP = [  # (name, lr, augment, epochs)
    ("mini_lr2e-4_aug0", 2e-4, 0, 30),
    ("mini_lr2e-4_aug2", 2e-4, 2, 30),
    ("mini_lr3e-4_aug2", 3e-4, 2, 30),
    ("mini_lr1e-4_aug2", 1e-4, 2, 30),
    ("mini_lr2e-4_aug4", 2e-4, 4, 30),
    ("mini_lr2e-4_aug0_e60", 2e-4, 0, 60),  # aug0 was still improving at epoch 30
]
if SMOKE:
    SWEEP = SWEEP[:2]
SMOKE_ARGS = ["--epochs", "1", "--limit-train", "200"] if SMOKE else []

status = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "stage": None, "done": [], "error": None, "notes": []}


def log(message: str):
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def save_status():
    STATUS.write_text(json.dumps(status, indent=1), encoding="utf-8")


def run(cmd: list[str], env: dict | None = None):
    """Run a command, streaming its output to the console and the log."""
    log("$ " + " ".join(str(c) for c in cmd))
    process = subprocess.Popen([str(c) for c in cmd], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, encoding="utf-8", errors="replace", env={**os.environ, **(env or {})})
    with open(LOG, "a", encoding="utf-8") as f:
        for line in process.stdout:
            if "\r" in line:  # progress bars: keep only the final state
                line = line.split("\r")[-1]
            print(line, end="", flush=True)
            f.write(line)
            f.flush()  # so progress is visible in the log while a long run is still going
    if process.wait() != 0:
        raise RuntimeError(f"command failed with exit code {process.returncode}: {' '.join(str(c) for c in cmd)}")


class SoftFail(Exception):
    """Part of a stage failed; keep going with the next stages and retry this one on the next run."""


def stage(name: str):
    def decorator(fn):
        def wrapper():
            marker = RESULTS / f".done_{name}"
            if marker.exists():
                log(f"== {name}: already done, skipping")
                if name not in status["done"]:
                    status["done"].append(name)
                return
            status["stage"] = name
            save_status()
            log(f"== {name}: starting")
            started = time.time()
            try:
                fn()
            except SoftFail as error:
                status["notes"].append(f"{name}: {error}")
                log(f"== {name}: INCOMPLETE ({error}). Continuing; running RUN_ME.bat again retries it.")
                save_status()
                return
            marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
            status["done"].append(name)
            log(f"== {name}: finished in {(time.time() - started) / 60:.1f} min")
            save_status()
        return wrapper
    return decorator


def train(name: str, base: str, *extra: str):
    out = RUNS / name
    if (out / "metrics.json").exists():
        log(f"   {name}: already trained")
        return json.loads((out / "metrics.json").read_text())
    run([PY, "-m", "pocket.train_joint", "--data", DATA, "--base", base, "--out", out, *extra, *SMOKE_ARGS])
    return json.loads((out / "metrics.json").read_text())


@stage("setup")
def setup():
    if SMOKE:
        log("smoke test: using the current environment")
        return
    driver_major = 0
    try:
        info = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True, check=True).stdout.strip()
        log(f"GPU: {info}")
        driver_major = int(re.split(r"[ ,.]+", info.split(",")[1].strip())[0])
        status["gpu"] = info
    except Exception as error:  # noqa: BLE001
        log(f"WARNING: nvidia-smi failed ({error}). Training will be slow without an NVIDIA GPU.")
    index = "cu130" if driver_major >= 580 else "cu128"
    status["cuda_build"] = index
    run([PY, "-m", "pip", "install", "--upgrade", "pip"])
    run([PY, "-m", "pip", "install", "--upgrade", "torch", "--index-url", f"https://download.pytorch.org/whl/{index}"])
    run([PY, "-m", "pip", "install", "--upgrade", "transformers", "safetensors"])
    check = subprocess.run([PY, "-c", "import torch, transformers; print(torch.__version__, transformers.__version__, "
                            "torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"],
                           capture_output=True, text=True)
    log(f"torch / transformers / CUDA / device: {check.stdout.strip()} {check.stderr.strip()[-300:]}")
    status["torch"] = check.stdout.strip()
    if "True" not in check.stdout:
        raise RuntimeError("PyTorch can't see the GPU. Update the NVIDIA driver (GeForce Experience / nvidia.com) and run again.")


@stage("sweep_v2")
def sweep():
    results = {}
    for name, lr, aug, epochs in SWEEP:
        metrics = train(name, STUDENT, "--lr", str(lr), "--augment", str(aug), "--epochs", str(epochs), "--patience", "10")
        results[name] = {"dev_em": metrics["dev_exact_match"], "test": metrics["test"], "lr": lr, "augment": aug}
        log(f"   {name}: dev EM {metrics['dev_exact_match']:.4f}  test EM {metrics['test']['exact_match']:.4f}")
    best = max(results, key=lambda k: results[k]["dev_em"])
    status["sweep"] = results
    status["best_sweep"] = best
    log(f"   best student config (by dev EM): {best}")


@stage("teacher_v2")
def teacher():
    # Slot-swap augmentation lowered dev EM in every sweep config, so the teacher trains on the original data.
    extra = [] if SMOKE else ["--lr", "2e-5", "--epochs", "15", "--patience", "4"]
    metrics = train("teacher_v2", TEACHER, *extra)
    status["teacher"] = {"base": TEACHER, "dev_em": metrics["dev_exact_match"], "test": metrics["test"], "params": metrics["params"]}


@stage("distill_v2")
def distill():
    best = status.get("best_sweep") or SWEEP[1][0]
    lr = str({n: l for n, l, _, _ in SWEEP}.get(best, 2e-4))
    results = {}
    for aug, epochs in ((0, 60), (2, 40)):  # with soft teacher labels, augmentation may help again; try both
        name = f"mini_distilled_aug{aug}"
        metrics = train(name, STUDENT, "--teacher", RUNS / "teacher_v2", "--lr", lr, "--augment", str(aug),
                        "--epochs", str(epochs), "--patience", "10")
        results[name] = {"dev_em": metrics["dev_exact_match"], "test": metrics["test"]}
        log(f"   {name}: dev EM {metrics['dev_exact_match']:.4f}  test EM {metrics['test']['exact_match']:.4f}")
    status["distill"] = results


@stage("tiny_v2")
def tiny():
    metrics = train("tiny_distilled", TINY, "--teacher", RUNS / "teacher_v2", "--lr", "5e-4", "--epochs", "80", "--patience", "12")
    status["tiny"] = {"dev_em": metrics["dev_exact_match"], "test": metrics["test"], "params": metrics["params"]}


@stage("baselines")
def baselines():
    results = {}
    for model in BASELINES:
        out_file = RESULTS / "baselines" / (model.replace("/", "__") + ".json")
        if not out_file.exists():
            limit = ["--limit", "5"] if SMOKE else []
            try:
                run([PY, "-m", "pocket.bench_llms", "--data", DATA, "--model", model, "--out", RESULTS / "baselines", *limit])
            except RuntimeError as error:  # one model failing shouldn't sink the rest
                log(f"   WARNING: {model} failed: {error}")
                status["notes"].append(f"{model} failed: {error}")
                continue
        data = json.loads(out_file.read_text())
        results[model] = {"params": data["params"], **data["metrics"]}
        log(f"   {model}: intent {data['metrics']['intent_accuracy']:.4f}  EM {data['metrics']['exact_match']:.4f}")
    status["baselines"] = results
    failed = [m for m in BASELINES if m not in results]
    if failed:
        raise SoftFail(f"failed: {', '.join(failed)}")


@stage("setup_v3")
def setup_v3():
    """DeBERTa-v3's tokenizer needs sentencepiece."""
    if SMOKE:
        return
    try:
        run([PY, "-m", "pip", "install", "--upgrade", "sentencepiece", "protobuf"])
    except RuntimeError as error:
        raise SoftFail(f"couldn't install sentencepiece ({error}); the DeBERTa teacher will be skipped")


@stage("teachers_v3")
def teachers_v3():
    """Four more teachers: RoBERTa-large with two other seeds, ELECTRA-large and DeBERTa-v3-large.
    With teacher_v2 they form a 5-model ensemble."""
    results = {}
    failed = []
    for name, base, lr, seed in (("teacher_s7", TEACHER, "2e-5", "7"), ("teacher_s42", TEACHER, "2e-5", "42"),
                                 ("teacher_electra", ELECTRA, "1.5e-5", "13"), ("teacher_deberta", DEBERTA, "1e-5", "13")):
        extra = [] if SMOKE else ["--lr", lr, "--epochs", "20", "--patience", "5"]
        try:
            metrics = train(name, base, "--seed", seed, *extra)
        except RuntimeError as error:
            log(f"   WARNING: {name} failed: {error}")
            failed.append(name)
            continue
        results[name] = {"base": base, "params": metrics["params"], "dev_em": metrics["dev_exact_match"], "test": metrics["test"]}
        log(f"   {name}: dev EM {metrics['dev_exact_match']:.4f}  test EM {metrics['test']['exact_match']:.4f}")
        status["teachers_v3"] = results
        save_status()
    if failed:
        raise SoftFail(f"failed: {', '.join(failed)}")


@stage("generate_v3")
def generate_v3():
    """~60k new commands written by a local LLM from TRAINING examples only (dataset sentences filtered out)."""
    extra = ["--prompts-per-intent", "2", "--batch", "8", "--max-new-tokens", "120"] if SMOKE else \
        ["--prompts-per-intent", "50", "--batch", "32"]
    error = None
    try:
        run([PY, "-m", "pocket.generate", "--data", DATA, "--model", GENERATOR, "--out", GENERATED, *extra])
    except RuntimeError as failure:
        error = failure
    count = sum(1 for _ in open(GENERATED, encoding="utf-8")) if GENERATED.exists() else 0
    status["generated"] = count
    stats_file = GENERATED.with_suffix(".stats.json")
    if stats_file.exists():
        status["generated_stats"] = json.loads(stats_file.read_text())
    log(f"   generated {count} new commands")
    if error:
        raise SoftFail(f"generation stopped early ({error}); {count} commands kept")


@stage("kd_v3")
def kd_v3():
    """Students learn from the teacher ensemble on the training set + the generated commands."""
    dev_em = {}
    for t in ("teacher_v2", "teacher_s7", "teacher_s42", "teacher_electra", "teacher_deberta"):
        if (RUNS / t / "metrics.json").exists():
            dev_em[t] = json.loads((RUNS / t / "metrics.json").read_text())["dev_exact_match"]
    if not dev_em:
        raise RuntimeError("no trained teacher found")
    best = max(dev_em.values())
    ensemble = [t for t, em in dev_em.items() if em >= best - 0.03]  # a teacher that trained badly is left out
    log("   teachers: " + ", ".join(f"{t} (dev EM {em:.4f}{'' if t in ensemble else ', LEFT OUT'})" for t, em in dev_em.items()))
    status["ensemble"] = ensemble

    teacher_args = ["--teacher", ",".join(str(RUNS / t) for t in ensemble)]
    count = sum(1 for _ in open(GENERATED, encoding="utf-8")) if GENERATED.exists() else 0
    generated = ["--unlabeled", GENERATED] if count >= (50 if SMOKE else 5000) else []
    if not generated:
        log(f"   only {count} generated commands; training on the original data alone")
    schedule = ["--unlabeled-limit", "100"] if SMOKE else ["--epochs", "20", "--patience", "6"]
    aug = ["--augment", "4", "--static-augment"]  # 4 fixed slot-swapped copies, so the teachers still run only once
    plan = [  # cheapest first
        ("pocket_v3", STUDENT, "2e-4", generated),
        ("pocket_v3_aug4", STUDENT, "2e-4", generated + aug),
        ("pocket_v3_nogen_aug4", STUDENT, "2e-4", aug),  # does the generated data help?
        ("pocket_tiny_v3", TINY, "5e-4", generated),
        ("pocket_tiny_v3_aug4", TINY, "5e-4", generated + aug),
        ("pocket_plus_v3", SMALL, "1e-4", generated),
        ("pocket_plus_v3_aug4", SMALL, "1e-4", generated + aug),
    ]
    results = {}
    failed = []
    for name, base, lr, extra in plan:
        try:
            metrics = train(name, base, "--lr", lr, *teacher_args, *extra, *schedule)
        except RuntimeError as error:
            log(f"   WARNING: {name} failed: {error}")
            failed.append(name)
            continue
        results[name] = {"base": base, "params": metrics["params"], "dev_em": metrics["dev_exact_match"], "test": metrics["test"]}
        log(f"   {name}: dev EM {metrics['dev_exact_match']:.4f}  test EM {metrics['test']['exact_match']:.4f}"
            f"  test intent {metrics['test']['intent_accuracy']:.4f}")
        status["kd_v3"] = results
        save_status()
    if failed:
        raise SoftFail(f"failed: {', '.join(failed)}")


@stage("summary_v3")
def summary_v3():
    students = {}
    for run_dir in sorted(RUNS.iterdir()):
        metrics_file = run_dir / "metrics.json"
        if metrics_file.exists() and not run_dir.name.startswith("teacher"):
            m = json.loads(metrics_file.read_text())
            students[run_dir.name] = {"base": m["base"], "params": m["params"], "dev_em": m["dev_exact_match"], "test": m["test"]}
    best_by_size = {}
    for base in sorted({v["base"] for v in students.values()}):
        best = max((k for k in students if students[k]["base"] == base), key=lambda k: students[k]["dev_em"])
        best_by_size[base] = best
        log(f"   best {base} by dev EM: {best} -> test {students[best]['test']}")
    teachers = {}
    for run_dir in sorted(RUNS.glob("teacher*")):
        if (run_dir / "metrics.json").exists():
            m = json.loads((run_dir / "metrics.json").read_text())
            teachers[run_dir.name] = {"params": m["params"], "dev_em": m["dev_exact_match"], "test": m["test"]}
    (RESULTS / "summary.json").write_text(json.dumps({
        "best_by_base": best_by_size, "students": students, "teachers": teachers, "baselines": status.get("baselines"),
        "generated": status.get("generated"), "generated_stats": status.get("generated_stats"),
        "ensemble": status.get("ensemble"), "gpu": status.get("gpu"), "torch": status.get("torch"),
    }, indent=1), encoding="utf-8")


def keep_awake():
    """Ask Windows not to sleep while this process runs (like a video player does). Ends when we exit."""
    if os.name != "nt":
        return
    try:
        import ctypes

        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        log("asked Windows to stay awake until training finishes")
    except Exception as error:  # noqa: BLE001
        log(f"could not request keep-awake ({error}); turn off sleep manually if the PC sleeps")


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    keep_awake()
    if STATUS.exists():
        previous = json.loads(STATUS.read_text())
        for key in ("sweep", "best_sweep", "teacher", "distill", "tiny", "baselines", "gpu", "torch", "cuda_build",
                    "teachers_v3", "generated", "generated_stats", "ensemble", "kd_v3"):
            if key in previous:
                status[key] = previous[key]
    log(f"Pocket AI pipeline{' (SMOKE TEST)' if SMOKE else ''}  python {sys.version.split()[0]}  root {ROOT}")
    try:
        for step in (setup, sweep, teacher, distill, tiny, setup_v3, teachers_v3, generate_v3, kd_v3, baselines, summary_v3):
            step()
        status["stage"] = "finished"
        status["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        save_status()
        incomplete = [n for n in status["notes"] if ": " in n and n.split(": ")[0] in
                      ("setup_v3", "teachers_v3", "generate_v3", "kd_v3", "baselines")]
        log("ALL DONE" + (f" (with warnings: {' | '.join(incomplete)})" if incomplete else ""))
    except Exception as error:  # noqa: BLE001
        status["error"] = f"{error}\n{traceback.format_exc()}"
        save_status()
        log("FAILED: " + str(error))
        log(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
