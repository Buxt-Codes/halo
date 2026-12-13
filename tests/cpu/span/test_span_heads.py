#!/usr/bin/env python
"""The heads: chunked scoring equals one pass, the windows bound the score tensors, and bf16 parameters run."""

import pytest
import torch

import halo.models.span_heads as span_heads
from halo.models.span_heads import ScoreHeads

HIDDEN, LENGTH = 24, 40


def _inputs():
    torch.manual_seed(0)
    states = [torch.randn(1, LENGTH, HIDDEN) for _ in range(4)]
    index = torch.tensor([[12, 20, 30, -1]])
    start = torch.tensor([[0, 0, 21, 0]])
    length = torch.tensor([[10, 10, 8, 0]])
    group = torch.zeros(1, LENGTH, dtype=torch.long)
    segment = torch.arange(LENGTH)[None] // 8
    return states, index, start, length, group, segment, [[(0, LENGTH)]]


def _heads():
    heads = ScoreHeads(HIDDEN, head_width=16, num_mixed_layers=4)
    torch.manual_seed(1)
    for parameter in heads.parameters():
        torch.nn.init.normal_(parameter, std=0.05)
    heads.confidence_temperature.fill_(1.0)
    return heads


def test_chunked_scoring_equals_one_pass(monkeypatch):
    heads, args = _heads(), _inputs()
    whole = heads(*args)
    monkeypatch.setattr(span_heads, "CHUNK_PAIRS", 10)  # one question per chunk
    chunked = heads(*args)
    for name in whole:
        torch.testing.assert_close(chunked[name], whole[name], msg=name)


def test_chunks_are_sized_by_their_own_longest_document(monkeypatch):
    monkeypatch.setattr(span_heads, "CHUNK_PAIRS", 100)
    assert span_heads._chunks([10, 10, 8, 0]) == [(0, 4, 10)]
    assert span_heads._chunks([30, 5, 5, 40, 3]) == [(0, 3, 30), (3, 5, 40)]
    assert span_heads._chunks([0, 0]) == [(0, 2, 1)]
    monkeypatch.setattr(span_heads, "CHUNK_QUESTIONS", 2)
    assert span_heads._chunks([1, 1, 1, 1, 1]) == [(0, 2, 1), (2, 4, 1), (4, 5, 1)]


def test_scores_cover_only_each_questions_window():
    out = _heads()(*_inputs())
    assert out["inside"].shape == (1, 4, 10)  # the longest window, not the 40-token row
    assert out["doc_mask"][0].sum(-1).tolist() == [10, 10, 8, 0]
    assert (out["inside"][~out["doc_mask"]] == span_heads.MASKED_LOGIT).all()


def test_chunked_backward_matches_one_pass(monkeypatch):
    def grads():
        heads = _heads()
        loss = sum(v.float().sum() for k, v in heads(*_inputs()).items() if k in ("inside", "begin", "answerable"))
        loss.backward()
        return [p.grad.clone() for p in heads.parameters() if p.grad is not None]

    whole = grads()
    monkeypatch.setattr(span_heads, "CHUNK_PAIRS", 10)
    for a, b in zip(whole, grads(), strict=True):
        torch.testing.assert_close(a, b, rtol=2e-3, atol=1e-4)  # chunks sum the attention in another order


def test_bf16_parameters_run_on_bf16_activations():
    heads = _heads().to(torch.bfloat16)
    states, *rest = _inputs()
    out = heads([s.to(torch.bfloat16) for s in states], *rest)
    assert out["inside"].dtype == torch.float32 and torch.isfinite(out["answerable"]).all()


def _layout_inputs():
    """One group: a 20-token document, then question block A (tokens 20-24) and block B (25-29)."""
    torch.manual_seed(2)
    states = [torch.randn(1, 30, HIDDEN) for _ in range(4)]
    segment = torch.tensor([[0] * 20 + [1] * 5 + [2] * 5])
    return (
        states,
        torch.tensor([[24, 29]]),
        torch.tensor([[0, 0]]),
        torch.tensor([[20, 20]]),
        torch.zeros_like(segment),
        segment,
        [[(0, 20)]],
    )


def _perturbed(token):
    states, *rest = _layout_inputs()
    for layer in states:
        layer[:, token] += 5.0
    return states, *rest


def test_a_question_pools_only_its_own_block():
    heads = _heads()
    base = heads(*_layout_inputs())["inside"][0, 1]
    sibling = heads(*_perturbed(22))["inside"][0, 1]  # block A's token, inside question B's look-back window
    own = heads(*_perturbed(27))["inside"][0, 1]  # block B's own token
    torch.testing.assert_close(sibling, base)
    assert not torch.allclose(own, base)


def _silenced():
    heads = _heads()
    with torch.no_grad():
        heads.attention_out.weight.zero_()
        heads.interaction_out.weight.zero_()
    return heads


def test_the_interaction_paths_start_inert_and_move_the_logits_once_trained():
    heads = _silenced()
    base = heads(*_layout_inputs())
    with torch.no_grad():
        for module in (heads.interaction_doc, heads.cross_query, heads.cross_key_value, heads.attention_qkv):
            module.weight.mul_(3.0)
    inert = heads(*_layout_inputs())
    torch.testing.assert_close(inert["inside"], base["inside"])
    for name in ("interaction_out", "attention_out"):
        trained = _silenced()
        with torch.no_grad():
            getattr(trained, name).weight.normal_(std=0.05)
        assert not torch.allclose(trained(*_layout_inputs())["inside"], base["inside"]), name


def test_document_tokens_attend_over_every_question_token_not_only_the_readout():
    heads = _silenced()
    with torch.no_grad():
        heads.interaction_out.weight.normal_(std=0.05)
    base = heads(*_layout_inputs())["inside"][0, 1]
    # Token 27 is inside question B's block but is not its readout (29), so only the cross-attention can see it.
    moved = heads(*_perturbed(27))["inside"][0, 1]
    assert (moved - base).abs().max() > 1e-5
    with torch.no_grad():
        heads.interaction_out.weight.zero_()
    quiet = heads(*_perturbed(27))["inside"][0, 1]
    torch.testing.assert_close(quiet, heads(*_layout_inputs())["inside"][0, 1])


def test_a_document_token_sees_the_tokens_after_it():
    """Perturbing token 15 reaches the logit at token 5 only through the attention, which looks backwards and forwards."""
    heads = _silenced()
    with torch.no_grad():
        heads.attention_out.weight.normal_(std=0.05)
    states, *rest = _layout_inputs()
    moved = [layer.clone() for layer in states]
    for layer in moved:
        layer[:, 15] += 5.0
    before, after = heads(states, *rest)["inside"][0, 1], heads(moved, *rest)["inside"][0, 1]
    assert (after[5] - before[5]).abs() > 1e-6
    with torch.no_grad():
        heads.attention_out.weight.zero_()
    before, after = heads(states, *rest)["inside"][0, 1], heads(moved, *rest)["inside"][0, 1]
    assert (after[5] - before[5]).abs() < 1e-6


def test_attention_never_crosses_groups():
    heads = _silenced()
    with torch.no_grad():
        heads.attention_out.weight.normal_(std=0.05)
    torch.manual_seed(3)
    states = [torch.randn(1, 40, HIDDEN) for _ in range(4)]
    segment = torch.tensor([[0] * 15 + [1] * 5 + [0] * 15 + [1] * 5])
    group = torch.tensor([[0] * 20 + [1] * 20])
    args = (
        torch.tensor([[19, 39]]),
        torch.tensor([[0, 20]]),
        torch.tensor([[15, 15]]),
        group,
        segment,
        [[(0, 15), (20, 35)]],
    )
    base = heads(states, *args)["inside"][0, 0]
    moved = [layer.clone() for layer in states]
    for layer in moved:
        layer[:, 25] += 5.0  # a token of the second group's document
    torch.testing.assert_close(heads(moved, *args)["inside"][0, 0], base)


@pytest.mark.parametrize("name", ["inside", "begin"])
def test_padded_question_scores_nothing(name):
    out = _heads()(*_inputs())
    assert out["doc_mask"][0, 3].sum() == 0 and (out[name][0, 3] == span_heads.MASKED_LOGIT).all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
