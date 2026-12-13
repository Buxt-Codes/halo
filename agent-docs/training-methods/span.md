# Span extraction

Question-conditioned span extraction on Gemma 4: one document, many questions, and per question zero or more highlighted spans, an answerable logit and an ordinal confidence. Trainer `SpanTrainer` (`halo/trainers/span/span_trainer.py`), script `scripts/training/span.py`, config `SpanConfig` (`halo/configs/span.py`), model `Gemma4ForSpanExtraction` (`halo/models/upstream/span_model.py`).

Plain FSDP2 data parallelism only. CP, PP, TP, EP and LoRA are refused: the heads read hidden states of several layers and every question's document window.

## Dataset

JSONL records `{doc, questions: [{text, spans: [[char_start, char_end]], answerable}]}`. `scripts/before_training/prepare_span_dataset.py --train train.jsonl --dev dev.jsonl --output_dir data/span` writes them as the directory `dataset` takes, with the dev records as the `test` split the run evaluates on. A record becomes a prefix (system prompt and document) and one block per question that ends in its readout token. Groups pack first fit decreasing into rows of at most `max_length` tokens, so every micro-batch holds about the same token count. A question that cannot fit beside its document goes to another group; an answerable question whose spans map to no token is dropped. The script logs the questions lost to packing.

## Model

The backbone is the release's text decoder, loaded under its own keys; the vision and audio towers are not built, and the token and per-layer embedding tables stay frozen. The heads (`halo/models/span_heads.py`) run in fp32 and train at a 20x effective learning rate through a weight reparametrisation, since the optimizer builder gives every parameter one rate. They mix four layers' hidden states. The question follows the document, so the document states never saw it and the head carries the interaction: a biaffine match of the readout token, plus a cross-attention in which every document token queries the last 96 tokens of the question's block, over document tokens that first pass one non-causal self-attention layer across their group's prefix.

## Attention

A question token sees its group's prefix and its own block, causally, never a sibling block or another group (`halo/models/attention/span_attention.py`). Sliding layers run FlexAttention block masks built from per-query key runs. Global layers (head_dim 512) run FlexAttention with small tiles on a GPU with about 200 KB of shared memory per block (H100: 127 TFLOPs forward against 46 for SDPA) while every group in the row is at most 16384 tokens, and SDPA per group otherwise. A CPU runs a dense mask of the same rule. The trainer compiles every FlexAttention graph before the first step, and with gradient checkpointing the recompute keeps each SDPA output instead of replaying a whole-row attention.

## Objective

Inside and begin binary cross-entropy per document token, an answerable logit, and a CORAL ordinal confidence over three levels from the token F1 of the model's own prediction. A document past `norm_tokens` tokens has its negatives scaled down, except within `boundary_tokens` of gold. The zero-span term pushes an unanswerable question's largest inside logit below `-none_margin`; it starts at `none_start_fraction` of training and ramps over `none_ramp_fraction`, since at full weight from step one it collapses the head. On an answerable question, a listwise term (`peak_weight`) lifts the gold inside logits over the 64 hardest non-gold tokens, and a hinge (`fire_weight`) pushes the best gold logit over `fire_margin`. Every field's type and default is in [Configuration Reference](../reference/configuration-reference.md#spanconfig).

## Evaluation

Training evaluation and `scripts/inference/span/evaluate.py` decode alike (`halo/models/span_metrics.py`). Each question is cut at `peak_ratio` of its own strongest inside probability, never under 0.05; spans are runs above the cut, split where begin is also above it. A question whose answerable probability is under `answer_threshold` predicts nothing. The script scores a checkpoint, or the release itself, on a directory of `.jsonl` files or a hub dataset:

```bash
python scripts/inference/span/evaluate.py --model checkpoints/gemma-4-e2b-span/checkpoint-1000 \
    --eval_data data/span/test --seed 0 --output result.json
```

`--seed` draws each file's sample of `--max_records_per_file` records and a release checkpoint's heads. The headline `score` is the mean over files of the gated token F1 over every question: an answerable question scores its token F1, an unanswerable one scores 1 when the model predicts nothing. A question that does not fit a row of `--max_length` tokens scores 0, and `coverage` reports the share scored. The output also holds exact span, span F1, `empty_on_answerable`, zero-span correctness (plain and gated), abstain AUROC, F1 and ECE, and confidence ECE.

## Launch

```bash
torchrun --nproc_per_node=1 scripts/training/span.py examples/span/gemma4/gemma4-e2b-span.yaml
```

The recipe is sized for one H100: two rows of 131,072 tokens per optimizer step. More GPUs multiply the rows per step.

`gradient_checkpointing_plan: auto` measures one fully checkpointed step, then checkpoints every k-th layer (or none) while the predicted peak fits 85% of device memory.
