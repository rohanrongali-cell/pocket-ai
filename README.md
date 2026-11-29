# Pocket: a voice-assistant brain that fits in one web page

Pocket turns everyday commands into actions: *"wake me up at seven tomorrow"* becomes **set an alarm** with time = *seven* and date = *tomorrow*. It runs entirely in your browser tab. There's no server, no API key and no internet connection.

**▶ [Try the live demo](https://rohanrongali-cell.github.io/pocket-ai/)**, or the bigger, slightly more accurate [Pocket-plus demo](https://rohanrongali-cell.github.io/pocket-ai/Pocket-plus.html).

To keep it offline, open a demo and press **Ctrl+S** (**Cmd+S** on a Mac) to save the page. The saved file works with no internet. The demo pages are single HTML files with the model inside (`index.html` 15 MB, `Pocket-plus.html` 39 MB), which is too big for GitHub's file viewer, so use the links above to open them.

- **Small:** 11.1M parameters, 11.4 MB of 8-bit weights. That's about 12× smaller than SmolLM2-135M, one of the smallest chat LLMs.
- **Accurate at its job:** it identifies 88.7% of commands correctly on Amazon's MASSIVE benchmark (2,974 test commands).
- **Fast and private:** it takes about 50 ms per command on an ordinary CPU, and nothing leaves the device.
- **Knows when it's unsure:** below 95% confidence it asks *"did you mean A or B?"* instead of guessing.

## Results

Full MASSIVE en-US test set (2,974 commands), all scored by the same code. Pocket numbers come from the 8-bit JavaScript engine shipped in the demo.

| Model | Parameters | Intent accuracy | Slot F1 | Exact match |
|---|---|---|---|---|
| **Pocket-tiny** | **4.4M** | **87.1%** | **77.2%** | **67.7%** |
| **Pocket** | **11.1M** | **88.7%** | **80.7%** | **71.3%** |
| **Pocket-plus** ([demo](https://rohanrongali-cell.github.io/pocket-ai/Pocket-plus.html)) | **28.6M** | **89.1%** | **81.8%** | **72.4%** |
| SmolLM2-135M-Instruct | 135M | 10.0% | 7.8% | 1.4% |
| LFM2-350M | 354M | 18.1% | 15.2% | 3.9% |
| SmolLM2-360M-Instruct | 362M | 10.9% | 12.2% | 2.4% |
| Qwen2.5-0.5B-Instruct | 494M | 33.2% | 15.3% | 6.3% |
| Qwen3-0.6B | 596M | 49.2% | 21.3% | 7.3% |
| Qwen2.5-1.5B-Instruct | 1.5B | 56.7% | 26.4% | 11.8% |

**Read this before quoting the table:** the general LLMs were **not fine-tuned**. Each was prompted with the full list of 60 intents and 55 slot types plus 18 worked examples, used greedy decoding, and had its answer parsed leniently. The fair claim is that *for this task, a small specialist model beats general LLMs many times its size when those are used off the shelf.* About 5–6% of MASSIVE test labels are debatable, so no honest model scores near 100%. Full details are in [MODEL_CARD.md](MODEL_CARD.md).

## How it was built

1. **Teachers.** Four large models (3× RoBERTa-large and DeBERTa-v3-large, 354–434M parameters) were fine-tuned on the MASSIVE training set. A fifth, ELECTRA-large, trained poorly and was left out.
2. **Practice data.** Qwen3-4B-Instruct-2507 wrote 53,495 new commands from training examples only. Any command within one word of a dev or test command was thrown out.
3. **Distillation.** Google's BERT-tiny, BERT-mini and BERT-small learned to copy the teachers' averaged answers on the training set, the practice commands and slot-swapped variations.
4. **Shipping.** The weights were quantized to 8 bits and packed into one HTML file, which runs on a 330-line pure-JavaScript transformer engine (`demo/pocket.js`).

Everything trained on one consumer GPU (RTX 5080). The full pipeline takes roughly 6 hours.

## Run it yourself

On Windows with an NVIDIA GPU, double-click `RUN_ME.bat`. It creates a Python environment, downloads the models, and runs every stage with progress in `results/log.txt`. It can be stopped and restarted safely. Then build the demo pages. This step needs [Node.js](https://nodejs.org), because it re-scores each model with the same JavaScript engine the pages use:

```
.venv\Scripts\python tools\make_report.py --results results --student pocket_v3_aug4 --tiny pocket_tiny_v3_aug4 --plus pocket_plus_v3_aug4 --out site
```

| Path | What it is |
|---|---|
| `pocket/` | data loading and scoring (`common.py`), training with distillation (`train_joint.py`), practice-command generator (`generate.py`), LLM baselines (`bench_llms.py`), 8-bit export (`export_js.py`) |
| `tools/run_all.py` | the whole pipeline, stage by stage |
| `tools/make_report.py` | re-scores the shipped models with the JavaScript engine, builds the demo pages and the model card |
| `demo/` | the JavaScript engine and the page template |
| `results/` | summary, benchmark numbers, LLM baseline outputs and the generated practice commands (`generated.jsonl` is 5 MB: use **Download raw file** to see it) |
| `data/` | MASSIVE 1.1 en-US (CC BY 4.0) |

## Limitations

It handles English only, and only the 60 MASSIVE intents (alarms, music, weather, calendar, lights, email, lists, news, transport, takeaway, quick questions…). It understands commands; it doesn't chat or answer questions. It reads text, so for voice, put any speech-to-text in front of it.

## License and credits

The code is MIT-licensed (see [LICENSE](LICENSE)). The data is MASSIVE by Amazon, CC BY 4.0. Please cite FitzGerald et al., 2022 (see `data/CITATION.md`). The base models are Google BERT (Apache-2.0), RoBERTa-large (MIT) and DeBERTa-v3-large (MIT). The practice commands were generated with Qwen3-4B-Instruct-2507 (Apache-2.0).
