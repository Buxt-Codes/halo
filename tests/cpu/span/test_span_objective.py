#!/usr/bin/env python
"""The span objective: dense targets from compact spans, finite gradients, and the zero-span term's ramp."""

import pytest
import torch

from halo.models.span_loss import SpanLossWeights, confidence_levels, negative_weights, span_objective, span_targets

LENGTH = 12


def _batch():
    # One row, three questions: two spans (touching), one span, none. Question 3 is padding (-1).
    return {
        "question_index": torch.tensor([[20, 21, 22, -1]]),
        "question_doc_start": torch.tensor([[1, 1, 1, 0]]),
        "question_doc_length": torch.tensor([[10, 10, 10, 0]]),
        "question_answerable": torch.tensor([[1, 1, 0, 0]]),
        "span_question": torch.tensor([[0, 0, 1, -1]]),
        "span_start": torch.tensor([[2, 5, 7, -1]]),
        "span_end": torch.tensor([[4, 6, 7, -1]]),
    }


def _outputs(requires_grad=True):
    torch.manual_seed(0)
    doc_mask = torch.zeros(1, 4, LENGTH, dtype=torch.bool)
    doc_mask[:, :3, :10] = True

    def leaf(*shape):
        return torch.randn(*shape, requires_grad=requires_grad)

    return {
        "inside": leaf(1, 4, LENGTH),
        "begin": leaf(1, 4, LENGTH),
        "answerable": leaf(1, 4),
        "confidence": leaf(1, 4, 2),
        "doc_mask": doc_mask,
    }


def test_targets_mark_spans_and_their_first_tokens():
    inside, begin = span_targets(_batch(), LENGTH)
    # Windows start at document token 1, so row-global spans shift down by one.
    assert inside[0, 0].nonzero().flatten().tolist() == [1, 2, 3, 4, 5]
    assert begin[0, 0].nonzero().flatten().tolist() == [1, 4]
    assert inside[0, 1].nonzero().flatten().tolist() == [6]
    assert inside[0, 2].sum() == 0 and inside[0, 3].sum() == 0


def test_objective_is_finite_and_reaches_every_head_output():
    outputs = _outputs()
    loss, parts = span_objective(outputs, _batch(), SpanLossWeights(), none_scale=1.0)
    loss.backward()
    assert torch.isfinite(loss)
    for name in ("inside", "begin", "answerable", "confidence"):
        assert outputs[name].grad is not None and outputs[name].grad.abs().sum() > 0, name
    assert parts["questions"] == 3
    # The padded question carries no gradient.
    assert outputs["answerable"].grad[0, 3] == 0


def test_zero_span_term_follows_its_scale():
    weights = SpanLossWeights()
    off, _ = span_objective(_outputs(False), _batch(), weights, none_scale=0.0)
    on, _ = span_objective(_outputs(False), _batch(), weights, none_scale=1.0)
    assert on > off


def test_negatives_of_long_documents_weigh_less():
    wide = SpanLossWeights(norm_tokens=4)
    narrow = SpanLossWeights(norm_tokens=10_000)
    a, _ = span_objective(_outputs(False), _batch(), wide, none_scale=0.0)
    b, _ = span_objective(_outputs(False), _batch(), narrow, none_scale=0.0)
    assert not torch.isclose(a, b)


def test_confidence_levels_bucket_token_f1():
    gold = torch.zeros(1, 3, 10)
    gold[:, :, :4] = 1
    predicted = torch.zeros(1, 3, 10, dtype=torch.bool)
    predicted[:, 0, :4] = True  # perfect
    predicted[:, 1, :3] = True  # f1 = 6/7 -> medium
    predicted[:, 2, 8:] = True  # none overlap
    levels = confidence_levels(predicted, gold, torch.ones(1, 3, 10, dtype=torch.bool))
    assert levels[0].tolist() == [2, 1, 0]


def _gold_logits(gold, elsewhere):
    outputs = _outputs()
    inside = torch.full((1, 4, LENGTH), elsewhere)
    inside[0, 0, 1:6] = gold  # question 0's gold tokens
    inside[0, 1, 6] = gold  # question 1's gold token
    outputs["inside"] = inside.requires_grad_()
    return outputs


def test_peak_term_rewards_mass_on_gold_and_ignores_unanswerable_questions():
    weights = SpanLossWeights(peak_weight=1.0, fire_weight=0.0)
    on_gold = span_objective(_gold_logits(4.0, -4.0), _batch(), weights, 0.0)[1]["loss_peak"]
    off_gold = span_objective(_gold_logits(-4.0, 4.0), _batch(), weights, 0.0)[1]["loss_peak"]
    assert on_gold < 0.01 < 1.0 < off_gold

    def grad(peak_weight):
        outputs = _gold_logits(0.0, 0.0)
        loss = span_objective(outputs, _batch(), SpanLossWeights(peak_weight=peak_weight, fire_weight=0.0), 0.0)[0]
        loss.backward()
        return outputs["inside"].grad

    added = grad(1.0) - grad(0.0)
    assert added[0, 2].abs().sum() == 0  # the unanswerable question
    assert added[0, 0, 1:6].max() < 0 < added[0, 0, 7:10].min()  # up on gold, down elsewhere


def test_peak_term_does_not_grow_with_document_length():
    def peak(width):
        doc = torch.zeros(1, 1, width, dtype=torch.bool)
        doc[..., :width] = True
        batch = {
            "question_index": torch.tensor([[width + 5]]),
            "question_doc_start": torch.tensor([[0]]),
            "question_doc_length": torch.tensor([[width]]),
            "question_answerable": torch.tensor([[1]]),
            "span_question": torch.tensor([[0]]),
            "span_start": torch.tensor([[3]]),
            "span_end": torch.tensor([[4]]),
        }
        outputs = {k: torch.zeros(1, 1, width) for k in ("inside", "begin")}
        outputs |= {"answerable": torch.zeros(1, 1), "confidence": torch.zeros(1, 1, 2), "doc_mask": doc}
        return span_objective(outputs, batch, SpanLossWeights(), 0.0)[1]["loss_peak"]

    assert peak(1000) == pytest.approx(peak(10_000).item(), rel=1e-6)


def test_negatives_near_gold_keep_full_weight_in_a_scaled_document():
    target = torch.zeros(1, 1, 12)
    target[0, 0, 5] = 1.0
    weights = negative_weights(target, torch.tensor([[0.25]]), boundary_tokens=2)
    assert weights[0, 0].tolist() == [0.25] * 3 + [1.0] * 5 + [0.25] * 4  # tokens 3..7
    assert (
        negative_weights(target, torch.tensor([[0.25]]), boundary_tokens=0)[0, 0]
        == torch.where(target[0, 0] > 0, 1.0, 0.25)
    ).all()


def test_the_boundary_band_raises_the_loss_of_a_long_document_only():
    def total(boundary_tokens, norm_tokens):
        weights = SpanLossWeights(norm_tokens=norm_tokens, boundary_tokens=boundary_tokens)
        return span_objective(_outputs(False), _batch(), weights, 0.0)[0]

    assert total(3, norm_tokens=4) > total(0, norm_tokens=4)  # documents of 10 tokens are scaled by 0.4
    torch.testing.assert_close(total(3, norm_tokens=10_000), total(0, norm_tokens=10_000))


def test_fire_term_is_a_hinge_on_the_best_gold_logit():
    weights = SpanLossWeights(peak_weight=0.0, fire_weight=1.0, fire_margin=1.0)
    parts = span_objective(_gold_logits(3.0, -9.0), _batch(), weights, 0.0)[1]
    assert parts["loss_fire"] == pytest.approx(torch.nn.functional.softplus(torch.tensor(-2.0)).item())
    low = span_objective(_gold_logits(-3.0, -9.0), _batch(), weights, 0.0)[1]["loss_fire"]
    assert low == pytest.approx(torch.nn.functional.softplus(torch.tensor(4.0)).item())


def test_the_peak_and_fire_terms_add_to_the_total_by_their_weights():
    outputs = _outputs(False)
    plain = span_objective(outputs, _batch(), SpanLossWeights(peak_weight=0.0, fire_weight=0.0), 1.0)[0]
    total, parts = span_objective(outputs, _batch(), SpanLossWeights(peak_weight=0.5, fire_weight=0.2), 1.0)
    assert total - plain == pytest.approx(0.5 * parts["loss_peak"].item() + 0.2 * parts["loss_fire"].item())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
