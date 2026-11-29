# Pocket: an offline command parser smaller than the smallest chat LLMs

Pocket reads a typed (or transcribed) assistant command and returns what the person wants (one of 60 intents) and the details (55 slot types: times, dates, places, people, songs, devices…). It runs entirely inside one web page, with no server and no internet connection.

## Models

| Model | Base | Parameters | Weights (8-bit) | Intent acc. | Slot F1 | Exact match |
|---|---|---|---|---|---|---|
| Pocket-tiny | Google BERT-tiny | 4.4M | 4.5 MB | 87.1% | 77.2% | 67.7% |
| Pocket | Google BERT-mini | 11.1M | 11.4 MB | 88.7% | 80.7% | 71.3% |
| Pocket-plus | Google BERT-small | 28.6M | 28.9 MB | 89.1% | 81.8% | 72.4% |

Scores are on the full MASSIVE en-US **test** set (2,974 commands), computed from the output of the 8-bit JavaScript engine that the demo page ships. The PyTorch scores of the same checkpoints are in `results/shipped.json`. Model selection (epochs, settings, which run to ship) used only the dev set (2,033 commands).

## Comparison with small general-purpose LLMs

| Model | Parameters | Intent acc. | Slot F1 | Exact match |
|---|---|---|---|---|
| **Pocket-tiny** | **4.4M** | **87.1%** | **77.2%** | **67.7%** |
| **Pocket** | **11.1M** | **88.7%** | **80.7%** | **71.3%** |
| **Pocket-plus** | **28.6M** | **89.1%** | **81.8%** | **72.4%** |
| SmolLM2-135M-Instruct | 135M | 10.0% | 7.8% | 1.4% |
| LFM2-350M | 354M | 18.1% | 15.2% | 3.9% |
| SmolLM2-360M-Instruct | 362M | 10.9% | 12.2% | 2.4% |
| Qwen2.5-0.5B-Instruct | 494M | 33.2% | 15.3% | 6.3% |
| Qwen3-0.6B | 596M | 49.2% | 21.3% | 7.3% |
| Qwen2.5-1.5B-Instruct | 1.5B | 56.7% | 26.4% | 11.8% |

**How the LLMs were tested (read this before quoting the table).** They were *not* fine-tuned. Each got the full list of 60 intents and 55 slot types plus 18 worked examples (one per scenario) in its prompt, answered with greedy decoding, and its answer was parsed leniently, then scored by the same code as Pocket. Fine-tuned, those models would score far higher. The fair claim is: *for this task, a 4–29M specialist model beats general LLMs that are 5–352× bigger when they're used off the shelf.*

## Asking when unsure

Pocket (11.1M) on the same test set:

| Rule | Answers directly | Right when it answers | Asks "did you mean A or B?" | Right action offered |
|---|---|---|---|---|
| always answer | 100.0% | 88.7% | 0.0% | 88.7% |
| ask below 90% confidence | 92.8% | 92.4% | 7.2% | 90.8% |
| ask below 95% confidence (demo setting) | 90.7% | 93.4% | 9.3% | 91.3% |
| ask below 99% confidence | 86.2% | 94.8% | 13.8% | 92.0% |

The demo threshold was chosen on the dev set. "Right action offered" means Pocket acted correctly, or asked and the right intent was one of its two options.

## Training

- **Labeled data:** MASSIVE 1.1 en-US train split (11,514 commands), dev split for model selection.
- **Teachers (knowledge distillation):** 3× RoBERTa-large, DeBERTa-v3-large, each fine-tuned on the same train split. The student matched the average of their softened predictions (temperature 2.0), mixed with the true labels (weight 0.3).
  - teacher_v2: RoBERTa-large, 354M params, test intent 90.3%, exact match 73.3%
  - teacher_s7: RoBERTa-large, 354M params, test intent 90.1%, exact match 73.8%
  - teacher_s42: RoBERTa-large, 354M params, test intent 89.5%, exact match 73.2%
  - teacher_deberta: DeBERTa-v3-large, 434M params, test intent 90.3%, exact match 73.7%
  - teacher_electra (ELECTRA-large) was trained too but left out of the ensemble: its dev exact match was only 44.3% (teachers more than 3 points below the best are dropped).
- **Extra practice commands:** 53,495 unlabeled commands written by Qwen3-4B-Instruct-2507 (Apache-2.0), prompted with training-set examples only, and labeled only by the teachers. Of the generated lines, 256 were dropped for matching a MASSIVE sentence and 1,028 for being within one word of a dev or test command.
- **Slot swapping:** 4 extra copies of each training command with slot values replaced by other training values of the same type.
- **Recipe:** AdamW (learning rate Pocket-tiny 0.0005, Pocket 0.0002, Pocket-plus 0.0001), batch 32, up to 20 epochs with early stopping on dev exact match (patience 6), bf16 mixed precision on one NVIDIA GeForce RTX 5080.

## Limitations

- English only, and only the 60 MASSIVE intents. Anything else is forced into the nearest intent.
- It understands commands; it doesn't chat, write, do math or answer questions. It can tell that "what's 12 times 8" is a math question so an app can hand it to a calculator.
- Text in, text out. For voice, put an offline speech-to-text model in front of it.
- About 5–6% of MASSIVE test labels are debatable (both Pocket and its far larger teachers confidently give the same other answer), so no honest model scores near 100% here.

## Licenses and credit

- Code: written for this project.
- Base models: DeBERTa-v3-large (MIT), Google BERT-mini (Apache-2.0), Google BERT-small (Apache-2.0), Google BERT-tiny (Apache-2.0), RoBERTa-large (MIT).
- Data: MASSIVE (CC BY 4.0): FitzGerald et al., 2022, *MASSIVE: A 1M-Example Multilingual Natural Language Understanding Dataset with 51 Typologically-Diverse Languages*. Credit is required when you share or sell anything built on it.
- Practice commands: generated with Qwen3-4B-Instruct-2507 (Apache-2.0).

## Claims you can make (all checkable from this repository)

- "Pocket is 11.1M parameters, 11.4 MB, and runs fully offline in a browser tab."
- "On Amazon's MASSIVE benchmark it identifies 88.7% of commands correctly; SmolLM2-135M-Instruct, 12× bigger, gets 10.0% when prompted with the same label list and examples."
- "Pocket-tiny is 4.4M parameters (4.5 MB) and identifies 87.1% of commands; Qwen2.5-1.5B-Instruct, 352× bigger, gets 56.7% with the same label list and examples in its prompt."
- "It was trained by distillation from larger models on one consumer GPU."

Don't claim it was trained from scratch, that it's a chatbot, or that the LLM comparison was against fine-tuned models.
