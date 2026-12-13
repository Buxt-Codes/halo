# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

| Field | Value |
|---|---|
| Track | ft-gemma |
| Model | google/gemma-4-E2B |
| Best-use track | modal |
| Team lead | @Buxt-Codes |
| Branch of the public fork | work |

## Links

| What | Where |
|---|---|
| Writeup and demo (Hugging Face Space) | https://huggingface.co/spaces/buxtcodes/GemmaSpan |
| Model | https://huggingface.co/buxtcodes/GemmaSpan-E2B |
| Training data | https://huggingface.co/datasets/buxtcodes/GemmaSpan-data |
| Eval data | https://huggingface.co/datasets/buxtcodes/GemmaSpan-eval |
| Code | https://github.com/Buxt-Codes/halo/tree/work |
| X post | https://x.com/buxt05/status/2132144274871607311 |

## What it does

GemmaSpan marks the exact words in a document that answer a question. If the answer is not there, it says so.

It is a new training method in Halo. Each question gets zero, one or many spans, an answerable score and a confidence. Every answer is a piece of the document, so the model cannot make up a quote.

A document and all its questions share one packed row. The document is read once, and one forward pass answers every question about it.

## Results

The score is the mean over files of the gated token F1. It is measured on `buxtcodes/GemmaSpan-eval`, which has 743 questions and gives about 690 per seed, on one RTX 3090 Ti.

| Seed | Base model | GemmaSpan |
|---|---|---|
| 0 | 0.2723 | 0.7623 |
| 1 | 0.1089 | 0.7635 |
| 2 | 0.3145 | 0.7581 |
| Mean | 0.2319 | 0.7613 |

The base model is `google/gemma-4-E2B` with span heads drawn from the seed. Each seed samples 100 records per file. Decoding uses a peak ratio of 0.7 and an answer threshold of 0.5.

A scan that ignores punctuation found 36 of the 380 evaluation documents with at least half of their words inside training documents. Without them GemmaSpan scores a mean of 0.7612 and the base model 0.2341. The full test split was not rescanned.

We also reran the command in the Halo hopper-1.3.0 image on one H100. The trained model scored 0.7633, 0.7636 and 0.7582 and the base model 0.2662, 0.1095 and 0.3121 for seeds 0, 1 and 2.

On the full test split of 91,458 questions in 31 files, GemmaSpan scores 0.5891. The eval subset holds only the six sources with open licences, and they are easier.

## Reproduce

Score the model with one command. It needs one GPU and takes about 2 minutes. For the base model, use `--model google/gemma-4-E2B`.

The command in `submission.yaml` first downloads this method from the public fork at commit `31f1df1b2ca4`, then runs the script below. So it also runs on an unmodified checkout of the base commit.

```bash
python scripts/inference/span/evaluate.py --model buxtcodes/GemmaSpan-E2B --eval_data buxtcodes/GemmaSpan-eval --seed 0
```

Train it with the commands below. The recipe reads `./data/span`, which `scripts/before_training/prepare_span_dataset.py` writes from `train.jsonl` and `dev.jsonl` of `buxtcodes/GemmaSpan-data`.

```bash
hf download buxtcodes/GemmaSpan-data train.jsonl dev.jsonl --repo-type dataset --local-dir .
python scripts/before_training/prepare_span_dataset.py --train train.jsonl --dev dev.jsonl --output_dir data/span
torchrun --nproc_per_node=1 scripts/training/span.py examples/span/gemma4/gemma4-e2b-span.yaml --report_to=none
```

Training ran on one Modal H100 for 39,820 s (11.1 h), launched by `competition/modal/launch_span.py`. The data is `buxtcodes/GemmaSpan-data`, and `competition/dataset_code` builds it.

## Where the code is

| Part | Path |
|---|---|
| Trainer | `halo/trainers/span/` |
| Model and heads | `halo/models/span_*.py`, `halo/models/upstream/span_model.py` |
| Attention | `halo/models/attention/span_attention.py` |
| Data rows | `halo/data/span_rows.py` |
| Scripts | `scripts/training/span.py`, `scripts/inference/span/evaluate.py` |
| Tests | `tests/cpu/span/` |

## Built on

Gemma 4 E2B, and the public datasets listed in `builds_on`. Filler passages come from Wikipedia, PG19 and FineWeb-Edu.

## Limits

It works on Gemma 4 only, with FSDP2 data parallelism. It refuses context, pipeline, tensor and expert parallelism and LoRA. We did not test it on Blackwell or on more than one GPU.

The model points at text and computes nothing. Gemma 4 with reasoning does better on counterfactual documents and arithmetic. Some training sources are for research use only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

@Buxt-Codes read and accepted the rules on 2026-12-08.
