# Span extraction

Span extraction trains Gemma 4 to mark the parts of a document that answer a question. A record holds one document and many questions. For each question the model gives zero or more spans, an answerable logit and a confidence on three levels.

The trainer is `SpanTrainer` (`halo/trainers/span/span_trainer.py`) and the script is `scripts/training/span.py`. The model is `Gemma4ForSpanExtraction` (`halo/models/upstream/span_model.py`). The config is `SpanConfig` (`halo/configs/span.py`), and [Configuration Reference](../reference/configuration-reference.md#spanconfig) lists every field with its default.

## Dataset

A JSONL record is `{doc, questions: [{text, spans: [[char_start, char_end]], answerable}]}`. This command turns the files into the directory that `dataset` takes. The dev records become the `test` split that the run evaluates on.

```bash
python scripts/before_training/prepare_span_dataset.py --train train.jsonl --dev dev.jsonl --output_dir data/span
```

A document and its questions share a group, and groups pack into rows of at most `max_length` tokens. Each question sees the document and its own tokens, and never another question. A question that does not fit the current group starts a new group with the same document. A question that cannot fit beside its document is dropped. So is an answerable question whose spans map to no token. The training script logs how many questions were lost.

## Objective

The main loss is a binary cross-entropy on each document token, for an inside channel and a begin channel. An answerable loss and an ordinal confidence loss are added to it. A zero-span term pushes the largest inside logit of an unanswerable question below `-none_margin`. It starts at `none_start_fraction` of training and ramps up over `none_ramp_fraction`, because at full weight from the first step it collapses the head.

## Training

```bash
torchrun --nproc_per_node=1 scripts/training/span.py examples/span/gemma4/gemma4-e2b-span.yaml
```

The recipe is sized for one H100. Each optimizer step takes two rows of 131,072 tokens, and more GPUs add more rows per step.

## Evaluation

Training evaluation and `scripts/inference/span/evaluate.py` decode the same way (`halo/models/span_metrics.py`). A question keeps the tokens whose inside probability is at least `peak_ratio` of its own highest, and never under 0.05. A span is a run of kept tokens, split where the begin probability also passes the cut. A question whose answerable probability is under `answer_threshold` predicts nothing.

```bash
python scripts/inference/span/evaluate.py --model checkpoints/gemma-4-e2b-span/checkpoint-1000 \
    --eval_data buxtcodes/GemmaSpan-eval --seed 0 --output result.json
```

The script scores a checkpoint or the release, on a directory of `.jsonl` files or a hub dataset. `--seed` picks the sample of `--max_records_per_file` records from each file. For the release it also draws the heads. The `score` is the mean over files of the gated token F1 over every question. An answerable question scores its token F1. An unanswerable question scores 1 when the model predicts nothing. A question that does not fit a row of `--max_length` tokens scores 0, and `coverage` gives the share that was scored. The output also holds exact span, span F1, `empty_on_answerable`, zero-span correctness, abstain AUROC, F1 and ECE, and confidence ECE.

## Limits

The method runs on Gemma 4 only, with plain FSDP2 data parallelism. CP, PP, TP, EP and LoRA are refused, because the heads read the hidden states of several layers and the document of every question. Global attention layers use FlexAttention only on a GPU with about 200 KB of shared memory per block, and only while every group in the row is at most 16,384 tokens. Otherwise they run SDPA for each group. On an H100 the FlexAttention forward ran at 127 TFLOPs and SDPA at 46.
