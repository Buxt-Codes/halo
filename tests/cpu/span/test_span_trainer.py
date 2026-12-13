#!/usr/bin/env python
"""``SpanTrainer`` end to end on CPU: it trains packed rows through the span objective, ramps the zero-span term, logs the
loss parts, and evaluates the span metrics."""

import pytest
import torch
from accelerate import PartialState
from datasets import Dataset
from transformers.models.gemma4 import Gemma4Config

from halo.configs.span import SpanConfig
from halo.data.span_rows import ROW_KEYS, pack_records
from halo.distributed.parallelism_config import ParallelismConfig
from halo.models.upstream.span_model import Gemma4ForSpanExtraction
from halo.trainers.span.span_trainer import SpanTrainer
from tests.common.models import TINY_GEMMA4_SPAN_CONFIG
from tests.common.tiny_models import word_level_tokenizer

PartialState(cpu=True)

WORDS = [f"w{i}" for i in range(40)]
MAX_LENGTH = 256


def _records(count: int) -> dict[str, list]:
    docs, questions = [], []
    for i in range(count):
        doc = " ".join(WORDS[(i + j) % 40] for j in range(12))
        start = doc.index(WORDS[(i + 3) % 40])
        docs.append(doc)
        questions.append(
            [
                {"text": "w1 w2", "spans": [[start, start + len(WORDS[(i + 3) % 40])]], "answerable": True},
                {"text": "w5", "spans": [], "answerable": False},
            ]
        )
    return {"doc": docs, "questions": questions}


def _rows(count: int) -> Dataset:
    tokenizer = word_level_tokenizer(WORDS)
    rows = pack_records(_records(count), tokenizer, MAX_LENGTH)
    assert set(rows) == set(ROW_KEYS)
    return Dataset.from_dict(rows)


def _model() -> Gemma4ForSpanExtraction:
    torch.manual_seed(0)
    text = {**TINY_GEMMA4_SPAN_CONFIG, "vocab_size": 64, "vocab_size_per_layer_input": 64}
    return Gemma4ForSpanExtraction(Gemma4Config(text_config=text, vision_config=None, audio_config=None))


def _trainer(tmp_path, **overrides) -> SpanTrainer:
    args = SpanConfig(
        output_dir=str(tmp_path),
        use_cpu=True,
        bf16=False,
        report_to="none",
        max_length=MAX_LENGTH,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        max_steps=4,
        learning_rate=1e-3,
        logging_steps=1,
        save_strategy="no",
        disable_dropout=False,
        **overrides,
    )
    return SpanTrainer(
        model=_model(),
        args=args,
        train_dataset=_rows(8),
        eval_dataset=_rows(4),
        processing_class=word_level_tokenizer(WORDS),
        parallelism_config=ParallelismConfig(),
    )


def test_training_logs_every_loss_part_and_moves_the_heads(tmp_path):
    trainer = _trainer(tmp_path)
    before = trainer.model.score_heads.mix.gain.detach().clone()
    trainer.train()
    logged = [entry for entry in trainer.state.log_history if "loss_inside" in entry]
    assert len(logged) == 4
    for name in (
        "loss_inside",
        "loss_begin",
        "loss_none",
        "loss_peak",
        "loss_fire",
        "loss_abstain",
        "loss_confidence",
        "zero_span_scale",
    ):
        assert all(name in entry and entry[name] == entry[name] for entry in logged), name
    assert not torch.equal(trainer.model.score_heads.mix.gain, before)


def test_the_zero_span_term_ramps_from_its_start_to_full_weight(tmp_path):
    trainer = _trainer(tmp_path, none_start_fraction=0.25, none_ramp_fraction=0.5)
    trainer.state.max_steps = 4
    trainer.model.train()
    scales = []
    for step in range(5):
        trainer.state.global_step = step
        scales.append(trainer.zero_span_scale())
    assert scales == [0.0, 0.0, 0.5, 1.0, 1.0]
    trainer.model.eval()
    assert trainer.zero_span_scale() == 1.0


def test_evaluation_reports_span_metrics_over_every_question(tmp_path):
    trainer = _trainer(tmp_path)
    metrics = trainer.evaluate()
    for name in ("token_f1", "span_f1", "zero_span_correct", "abstain_auroc", "abstain_ece", "confidence_ece"):
        assert f"eval_{name}" in metrics, name
    assert metrics["eval_questions"] == 8
    assert "eval_loss" in metrics


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
