# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

| Field | Value |
|---|---|
| Track | ft-gemma |
| Model | google/gemma-4-E2B |
| Category (optimization tracks) | none, a post-training track |
| Reference row (optimization tracks) | none |
| Best-use tracks | modal |
| Team lead | @Buxt-Codes |
| Branch of the public fork that holds the final code | work |

## What changed and why

We added a new training method to Halo. It fine-tunes Gemma 4 E2B to highlight the answer to each question in a document. Each question gets zero, one or many spans, an answerable logit and a confidence on three levels. Every answer is a piece of the document, so the model cannot make up a quote.

A document and all its questions share one packed row. The document is computed once. Each question sees only the document and its own tokens. So one forward pass answers every question about a document.

The code is in `halo/trainers/span/`, `halo/models/span_*.py`, `halo/models/upstream/span_model.py`, `halo/models/attention/span_attention.py`, `halo/data/span_rows.py`, `scripts/training/span.py` and `scripts/inference/span/evaluate.py`. The tests are in `tests/cpu/span/`.

## Result

The trained model `buxtcodes/GemmaSpan-E2B` scores 0.7613. The base model `google/gemma-4-E2B`, with span heads drawn from the seed, scores 0.2319. Both are the mean over seeds 0, 1 and 2 on the public evaluation subset `buxtcodes/GemmaSpan-eval`, which has 743 questions.

The score is the mean over files of the gated token F1 over every question. Each seed samples 100 records per file. Decoding uses a peak ratio of 0.7 and an answer threshold of 0.5. The runs were on one RTX 3090 Ti.

| Seed | Base | Trained |
|---|---|---|
| 0 | 0.2723 | 0.7623 |
| 1 | 0.1089 | 0.7635 |
| 2 | 0.3145 | 0.7581 |

On the full held-out test split the trained model scores 0.5891. That split has 31 files and 91,458 questions. The evaluation subset holds only the six test sources with open licences, and they are easier than the whole split.

## How to reproduce

```bash
python scripts/inference/span/evaluate.py --model buxtcodes/GemmaSpan-E2B --eval_data buxtcodes/GemmaSpan-eval --seed 0
```

It needs one GPU and takes about 2 minutes, with the model download. To score the base model, pass `--model google/gemma-4-E2B`.

Training ran on one Modal H100 for 39,820 s (11.1 h). `competition/modal/launch_span.py` launched it. It reads the directory that `scripts/before_training/prepare_span_dataset.py` writes from `buxtcodes/GemmaSpan-data`.

```bash
torchrun --nproc_per_node=1 scripts/training/span.py examples/span/gemma4/gemma4-e2b-span.yaml --report_to=none
```

The code that builds the dataset is in `competition/dataset_code`.

## What it builds on

It builds on google/gemma-4-E2B and the public datasets listed in `builds_on`. These are SQuAD 2.0, MRQA, DuoRC, MuSiQue, Quoref, DROP, CUAD, MultiSpanQA, CoNLL-2003, OntoNotes 5.0, ContractNLI, ROPES, CLAPnq, TyDi QA, SubjQA, Qasper, COVID-QA, AdversarialQA and Pile-NER-type, with filler passages from Wikipedia, PG19 and FineWeb-Edu.

## Limits

The method works on Gemma 4 only, with FSDP2 data parallelism. It refuses context, pipeline, tensor and expert parallelism and LoRA. We trained it on one H100 and tested it on an RTX 3090 Ti. We did not test it on Blackwell or on more than one GPU.

The model points at text and computes nothing. So Gemma 4 with reasoning does better on counterfactual documents and arithmetic. Several source datasets are for research or non-commercial use only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

@Buxt-Codes read and accepted the rules on 2026-12-08.
