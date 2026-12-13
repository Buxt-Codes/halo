#!/usr/bin/env python
"""Question-conditioned span extraction on Gemma 4: one document, many questions, per question zero or more highlighted
spans, an answerable logit and an ordinal confidence. Records pack into rows of at most ``max_length`` tokens.

Modes: FSDP2 data parallelism. CP, PP, TP, EP and LoRA are not supported: the heads read hidden states of several layers
and every question's document window."""

import logging

from datasets import DatasetDict

from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.configs.span import SpanConfig, SpanScriptArguments
from halo.data.pipeline.coordinated_map import coordinated_map, resolve_map_num_proc
from halo.data.span_rows import PACKING_WINDOW, pack_records
from halo.entrypoints.data_setup import load_script_datasets
from halo.entrypoints.model_setup import apply_max_length, load_model_and_tokenizer, log_model_info
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.models.attention.span_attention import attention_saving_context
from halo.models.upstream.span_model import Gemma4ForSpanExtraction
from halo.runtime.collectives import barrier
from halo.runtime.ranks import is_global_main_process
from halo.trainers.construction.training_args_overrides import uses_evaluation
from halo.trainers.span.span_trainer import SpanTrainer

logger = logging.getLogger(__name__)


def packed_split(split, tokenizer, max_length: int, num_proc: int):
    """The records of ``split`` as packed rows, with the questions lost to the row budget reported."""
    questions_in = sum(len(record) for record in split["questions"])
    packed = coordinated_map(
        split,
        pack_records,
        num_proc=num_proc,
        batched=True,
        batch_size=PACKING_WINDOW,
        remove_columns=split.column_names,
        desc="Packing rows for span extraction",
        fn_kwargs={"tokenizer": tokenizer, "max_length": max_length},
    )
    questions_out = sum(len(indices) for indices in packed["question_index"])
    if is_global_main_process():
        lost = questions_in - questions_out
        logger.info(
            f"Packed {len(split)} records into {len(packed)} rows of at most {max_length} tokens; "
            f"{lost} of {questions_in} questions ({lost / max(questions_in, 1):.2%}) did not fit or had no span token."
        )
    if questions_out == 0:
        raise ValueError("No question survived packing; check max_length against the document lengths.")
    return packed


def main():
    args, span_config, model_config, dist_args = parse_script_args(
        SpanScriptArguments, SpanConfig, ModelArguments, ParallelismArguments
    )
    context = init_training_script(
        args, span_config, model_config, dist_args, script_prefix="span", trainer_cls=SpanTrainer
    )
    parallelism_config = context.parallelism_config
    ds, dataset_presharded = load_script_datasets(args, parallelism_config)

    model, tokenizer = load_model_and_tokenizer(
        context,
        span_config,
        model_config,
        args,
        model_class=Gemma4ForSpanExtraction,
        attn_default="sdpa",
    )
    tokenizer = apply_max_length(span_config, args, model, tokenizer)
    # The token and per-layer embedding tables (about 2.3B of E2B's parameters) give a span head nothing to learn.
    for name, parameter in model.named_parameters():
        if "embed_tokens" in name:
            parameter.requires_grad_(False)
    log_model_info(model, tokenizer)

    splits = ("train", "test") if uses_evaluation(span_config) else ("train",)
    num_proc = resolve_map_num_proc(span_config.dataset_num_proc)
    ds = DatasetDict({name: packed_split(ds[name], tokenizer, span_config.max_length, num_proc) for name in splits})
    barrier()

    if span_config.gradient_checkpointing:
        # Keeps each global layer's attention output, so backward does not replay a whole-row attention.
        span_config.gradient_checkpointing_kwargs = {
            **(span_config.gradient_checkpointing_kwargs or {}),
            "use_reentrant": False,
            "context_fn": attention_saving_context,
        }
    callbacks = configure_balancing_and_build_callbacks(args, span_config, model, context, packed_rows=True)
    trainer = SpanTrainer(
        model=model,
        processing_class=tokenizer,
        args=span_config,
        train_dataset=ds["train"],
        eval_dataset=ds.get("test"),
        callbacks=callbacks,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
    )
    run_trainer(trainer, context, method_name="Span extraction")


if __name__ == "__main__":
    with_distributed_teardown(main)()
