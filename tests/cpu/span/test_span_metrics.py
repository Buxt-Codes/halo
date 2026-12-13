#!/usr/bin/env python
"""Span decoding and the aggregate metrics."""

import numpy as np
import pytest
import torch

from halo.models.span_metrics import (
    DECODE_FLOOR,
    aggregate,
    auroc,
    batch_question_records,
    decode_spans,
    decode_threshold,
    expected_calibration_error,
    question_record,
)


def test_runs_split_where_begin_fires():
    inside = np.array([0, 1, 1, 1, 1, 0, 1, 0.0])
    begin = np.array([0, 1, 0, 0, 1, 0, 1, 0.0])
    assert decode_spans(inside, begin, 0.5) == [(1, 3), (4, 4), (6, 6)]
    assert decode_spans(np.zeros(5), np.zeros(5), 0.5) == []


def test_question_record_scores_overlap_and_zero_span():
    gold_inside = np.array([0, 1, 1, 0, 0.0])
    gold_begin = np.array([0, 1, 0, 0, 0.0])
    exact = question_record(gold_inside, gold_begin, gold_inside, gold_begin, 0.9, 0.8, 0.5)
    assert exact["token_f1"] == 1.0 and exact["exact_span"] == 1.0 and exact["answerable"] == 1.0
    miss = question_record(np.zeros(5), np.zeros(5), gold_inside, gold_begin, 0.9, 0.8, 0.5)
    assert miss["token_f1"] == 0.0 and miss["empty"] == 1.0
    none = question_record(np.zeros(5), np.zeros(5), np.zeros(5), np.zeros(5), 0.1, 0.1, 0.5)
    assert none["token_f1"] == 1.0 and none["answerable"] == 0.0 and none["empty"] == 1.0


def test_aggregate_separates_answerable_from_unanswerable():
    gold = np.array([0, 1, 1, 0.0])
    zeros = np.zeros(4)
    records = [
        question_record(gold, gold, gold, np.array([0, 1, 0, 0.0]), 0.9, 0.9, 0.5),
        question_record(zeros, zeros, zeros, zeros, 0.2, 0.1, 0.5),
        question_record(gold, gold, zeros, zeros, 0.7, 0.5, 0.5),  # false span on an unanswerable question
    ]
    result = aggregate(records, 0.5)
    assert result["zero_span_correct"] == 0.5 and result["zero_span_correct_gated"] == 0.5
    assert result["empty_on_answerable"] == 0.0 and result["questions"] == 3.0
    assert result["abstain_auroc"] == 1.0  # both unanswerable questions score under the one answerable


def test_peak_ratio_cuts_each_question_at_its_own_peak_and_never_under_the_floor():
    inside = np.array([0, 0.2, 0.45, 0.3, 0, 0.4, 0.1, 0.0])
    begin = np.zeros(8)

    def decode(ratio):
        return decode_spans(inside, begin, decode_threshold(inside, ratio))

    assert decode(0.5) == [(2, 3), (5, 5)]  # the cut is 0.225: the 0.2 token falls under it, the far 0.4 stays
    assert decode(0.3) == [(1, 3), (5, 5)]
    faint = np.array([0.06, 0.055, 0.0, 0.0])
    assert decode_threshold(faint, 0.1) == DECODE_FLOOR
    assert decode_spans(faint, np.zeros(4), decode_threshold(faint, 0.1)) == [(0, 1)]
    quiet = np.array([0.04, 0.03, 0.0])
    assert decode_spans(quiet, np.zeros(3), decode_threshold(quiet, 0.5)) == []  # a peak under the floor is empty
    assert decode_threshold(np.zeros(0), 0.5) == DECODE_FLOOR
    split = np.array([0, 0.45, 0.4, 0.3, 0.0])
    cut = decode_threshold(split, 0.5)
    assert decode_spans(split, np.array([0, 0, 0, 0.3, 0.0]), cut) == [(1, 2), (3, 3)]  # a begin over the cut splits


def test_a_faint_answer_on_gold_is_decoded_and_the_gate_still_decides():
    gold, begin = np.array([0, 1, 1, 0, 0.0]), np.array([0, 1, 0, 0, 0.0])
    faint = np.array([0, 0.3, 0.4, 0.0, 0.0])  # under a fixed 0.5 cut, right on the gold span
    relative = question_record(faint, np.zeros(5), gold, begin, 0.9, 0.5, 0.5)
    assert relative["empty"] == 0.0 and relative["token_f1"] == 1.0
    accepted = aggregate([relative], 0.5)
    assert accepted["score"] == 1.0 and accepted["empty_on_answerable"] == 0.0
    assert accepted["confidence_ece"] == pytest.approx(0.5)  # the confidence is judged on the decoded span
    abstained = question_record(faint, np.zeros(5), gold, begin, 0.2, 0.5, 0.5)
    assert aggregate([abstained], 0.5)["score"] == 0.0  # the answerable gate still decides
    unanswerable = question_record(faint, np.zeros(5), np.zeros(5), np.zeros(5), 0.9, 0.5, 0.5)
    assert aggregate([unanswerable], 0.5)["zero_span_correct"] == 0.0  # a span on an unanswerable question costs


def test_batch_records_carry_the_peak_ratio_into_every_question():
    logit = lambda p: float(np.log(p / (1 - p)))  # noqa: E731
    inside = torch.tensor([[[logit(0.01), logit(0.3), logit(0.4), logit(0.01), logit(0.01)]]])
    outputs = {
        "inside": inside,
        "begin": torch.full_like(inside, -9.0),
        "answerable": torch.tensor([[3.0]]),
        "confidence": torch.zeros(1, 1, 2),
    }
    batch = {
        "question_index": torch.tensor([[0]]),
        "question_doc_start": torch.tensor([[0]]),
        "question_doc_length": torch.tensor([[5]]),
        "span_question": torch.tensor([[0]]),
        "span_start": torch.tensor([[1]]),
        "span_end": torch.tensor([[2]]),
    }
    relative = batch_question_records(outputs, batch, 0.5)[0]
    assert relative["empty"] == 0.0 and relative["token_f1"] == 1.0
    narrow = batch_question_records(outputs, batch, 0.9)[0]  # the cut 0.36 keeps the 0.4 token alone
    assert narrow["token_f1"] == pytest.approx(2 / 3)


def test_auroc_and_calibration_edge_cases():
    assert auroc(np.array([0.1, 0.9]), np.array([False, True])) == 1.0
    assert np.isnan(auroc(np.array([0.1, 0.2]), np.array([True, True])))
    assert expected_calibration_error(np.array([1.0, 1.0]), np.array([1.0, 0.0])) == 0.5


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
