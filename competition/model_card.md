---
library_name: transformers
license: apache-2.0
license_link: https://ai.google.dev/gemma/docs/gemma_4_license
pipeline_tag: question-answering
base_model:
- google/gemma-4-E2B
datasets:
- buxtcodes/GemmaSpan-data
tags:
- span-extraction
- question-answering
- extractive
- halo
- white-circle-halo-competition
---

# GemmaSpan-E2B

This model is for the White Circle Halo Competition, track `ft-gemma`. It is `google/gemma-4-E2B` fine-tuned with Halo's span extraction method.

## Highlights

Given a document and a question, GemmaSpan highlights the answer in the document instead of writing one.

- Every span is a substring of the document, so a quote cannot be invented.
- An answerable head says when the document holds no answer.
- All questions about a document share one forward pass, and no tokens are generated.
- Lists and entities come back as several spans of one question.

## Model overview

- Type: Gemma 4 text decoder with span heads (`Gemma4ForSpanExtraction`), bf16 safetensors
- Training: full fine-tune of `google/gemma-4-E2B`, embeddings frozen, one epoch on [GemmaSpan-data](https://huggingface.co/datasets/buxtcodes/GemmaSpan-data)
- Layers: 35, with 8 query heads and 1 KV head, and a sliding window of 512 beside global layers
- Documents: trained up to 32,768 tokens
- Output per question: inside and begin logits per document token, an answerable logit and a three-level confidence
- Decoding: cut at 0.7 of the question's peak inside probability and never under 0.05, abstain under an answerable probability of 0.5

## Quickstart

The heads are not part of stock `transformers`. The model loads with the span code of the [Halo competition fork](https://github.com/Buxt-Codes/halo). This command scores it on the public evaluation subset. `--eval_data` also takes a directory of `.jsonl` files.

```bash
python scripts/inference/span/evaluate.py --model buxtcodes/GemmaSpan-E2B --eval_data buxtcodes/GemmaSpan-eval --seed 0
```

A record is `{"doc": str, "questions": [{"text": str, "spans": [[char_start, char_end]], "answerable": bool}]}`. The [GemmaSpan Space](https://huggingface.co/spaces/buxtcodes/GemmaSpan) runs the model on benchmark documents next to prompted Gemma 4 models, and holds the optimised inference code under `app/fast`.

## Evaluation

Each question scores its token F1 when the model answers, and 1 when it correctly abstains. The score is the mean over files.

| Evaluation | Questions | Base model, fresh heads | GemmaSpan-E2B |
|---|---|---|---|
| [GemmaSpan-eval](https://huggingface.co/datasets/buxtcodes/GemmaSpan-eval), seeds 0 / 1 / 2 | 743 | 0.2723 / 0.1089 / 0.3145 | 0.7623 / 0.7635 / 0.7581 |
| Held-out test, 31 files | 91,458 | not run | 0.5891 |

The Gemma 4 baselines run with reasoning mode on, marked (reasoning), and with it off. The 26B-A4B is the AWQ 4-bit build. They quote the answer as constrained JSON, may abstain, and reason for at most 8,000 tokens. They ran on a subset of the test set.

| Model, 5,794 questions over 29 files | Score |
|---|---|
| **GemmaSpan-E2B** | **0.600** |
| Gemma 4 26B-A4B (reasoning) | 0.577 |
| Gemma 4 26B-A4B | 0.474 |
| Gemma 4 E2B (reasoning) | 0.419 |
| Gemma 4 E2B | 0.328 |

## Best practices

1. Use it to find and quote text, such as entities, contract clauses and answers in web or Wikipedia pages. Gemma 4 with reasoning does better on counterfactual documents, arithmetic and short instruction-style extraction, where the spans can break into pieces.
2. Send abstained or low-confidence answers to a person or a larger model.
3. Keep a pass under 24,000 tokens and read longer documents in windows.

## Limitations

NewsQA, the TriviaQA and SearchQA copies, CoNLL-2003, OntoNotes 5.0 and Pile-NER-type are for research or non-commercial use. Check each licence and the Gemma terms before any use beyond the competition.

## Citation

```
@misc{gemmaspan2026,
  title  = {GemmaSpan: question-conditioned span extraction on Gemma 4 E2B},
  author = {Team Buxt-Codes},
  year   = {2026},
  note   = {White Circle Halo Competition, track ft-gemma}
}
```
