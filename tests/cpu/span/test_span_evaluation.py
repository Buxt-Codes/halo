#!/usr/bin/env python
"""The evaluation driver on CPU: it loads a headless release checkpoint, samples each file by seed, and
reports a headline score over every file."""

import json

import pytest
import torch
from transformers.models.gemma4 import Gemma4Config, Gemma4ForConditionalGeneration

from halo.entrypoints.span_evaluation import evaluate_model, sample_records
from halo.models.span_metrics import aggregate
from tests.common.models import TINY_GEMMA4_SPAN_CONFIG
from tests.common.tiny_models import word_level_tokenizer

WORDS = [f"w{i}" for i in range(40)]


def _write_files(root):
    for name in ("alpha", "beta"):
        lines = []
        for i in range(12):
            doc = " ".join(WORDS[(i + j) % 40] for j in range(12))
            word = WORDS[(i + 3) % 40]
            start = doc.index(word)
            lines.append(
                json.dumps(
                    {
                        "doc": doc,
                        "questions": [
                            {"text": "w1", "spans": [[start, start + len(word)]], "answerable": True},
                            {"text": "w5", "spans": [], "answerable": False},
                        ],
                    }
                )
            )
        (root / f"{name}.jsonl").write_text("\n".join(lines))


@pytest.fixture(scope="module")
def release(tmp_path_factory):
    path = tmp_path_factory.mktemp("release")
    text = {**TINY_GEMMA4_SPAN_CONFIG, "vocab_size": 64, "vocab_size_per_layer_input": 64}
    torch.manual_seed(0)
    Gemma4ForConditionalGeneration(
        Gemma4Config(text_config=text, vision_config=None, audio_config=None)
    ).save_pretrained(path)
    word_level_tokenizer(WORDS).save_pretrained(path)
    return path


def test_the_headline_score_counts_a_gated_answer_as_empty():
    base = {"answerable": 1.0, "token_f1": 1.0, "exact_span": 1.0, "span_f1": 1.0, "empty": 0.0, "max_inside": 1.0}
    records = [
        {**base, "answerable_probability": 0.9, "confidence_high_probability": 0.5, "confidence_correct": 1.0},
        {**base, "answerable_probability": 0.1, "confidence_high_probability": 0.5, "confidence_correct": 1.0},
        {
            **base,
            "answerable": 0.0,
            "token_f1": 0.0,
            "empty": 0.0,
            "answerable_probability": 0.9,
            "confidence_high_probability": 0.5,
            "confidence_correct": 0.0,
        },
        {
            **base,
            "answerable": 0.0,
            "token_f1": 1.0,
            "empty": 1.0,
            "answerable_probability": 0.1,
            "confidence_high_probability": 0.5,
            "confidence_correct": 1.0,
        },
    ]
    # Answered and right 1; abstained on an answerable 0; spurious span on an unanswerable 0; abstained on one 1.
    assert aggregate(records, 0.5)["score"] == 0.5


def test_a_seed_picks_the_same_sample_every_time_and_a_different_one_for_another(tmp_path):
    _write_files(tmp_path)
    first = sample_records(tmp_path / "alpha.jsonl", 0, 5)
    assert first == sample_records(tmp_path / "alpha.jsonl", 0, 5)
    assert first != sample_records(tmp_path / "alpha.jsonl", 1, 5)


def test_a_headless_checkpoint_is_scored_per_seed_over_every_file(release, tmp_path):
    _write_files(tmp_path)
    one = evaluate_model(str(release), str(tmp_path), 0, 5, 256)
    again = evaluate_model(str(release), str(tmp_path), 0, 5, 256)
    other = evaluate_model(str(release), str(tmp_path), 1, 5, 256)
    assert sorted(one["files"]) == ["alpha", "beta"]
    assert one["files"]["alpha"]["questions_total"] == 10
    assert 0.0 <= one["score"] <= 1.0 and one["coverage"] == 1.0
    assert one["score"] == again["score"]
    assert one["score"] != other["score"]


def test_questions_that_fit_no_row_score_zero_and_do_not_crash_the_run(release, tmp_path):
    _write_files(tmp_path)
    result = evaluate_model(str(release), str(tmp_path), 0, 5, 8)
    assert result["score"] == 0.0 and result["coverage"] == 0.0
    assert result["files"]["alpha"]["questions_total"] == 10


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
