#!/usr/bin/env python
"""The kernel-side attention paths against the dense reference rule, on random layouts: the key-run bounds, the
FlexAttention block mask built from them, and the per-group global path."""

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import CheckpointPolicy, checkpoint

from halo.models.attention.span_attention import (
    FLEX_TILE,
    PAD_GROUP,
    SpanLayout,
    _per_group_global,
    _save_attention_outputs,
    _sdpa,
    allowed_pairs,
    attention_saving_context,
    key_runs,
    runs_block_mask,
)


def _random_row(seed, pad):
    generator = torch.Generator().manual_seed(seed)
    group, seg, pos = [], [], []
    for g in range(int(torch.randint(1, 4, (1,), generator=generator))):
        prefix = int(torch.randint(5, 150, (1,), generator=generator))
        group += [g] * prefix
        seg += [0] * prefix
        pos += list(range(prefix))
        for k in range(1, int(torch.randint(1, 5, (1,), generator=generator)) + 1):
            size = int(torch.randint(2, 9, (1,), generator=generator))
            group += [g] * size
            seg += [k] * size
            pos += list(range(prefix, prefix + size))
    group += [PAD_GROUP] * pad
    seg += [0] * pad
    pos += [0] * pad
    return torch.tensor(group), torch.tensor(seg), torch.tensor(pos)


def _dense(group, seg, pos, window):
    idx = torch.arange(len(group))
    return allowed_pairs(group, seg, pos, idx[:, None], idx[None, :], window)


@pytest.mark.parametrize("window", [None, 7, 64])
@pytest.mark.parametrize("seed", range(6))
def test_runs_expand_to_the_reference_mask(seed, window):
    group, seg, pos = _random_row(seed, pad=5)
    f1, l1, f2, l2 = (t.long() for t in key_runs(group, seg, pos, window))
    k = torch.arange(len(group))[None, :]
    expanded = ((k >= f1[:, None]) & (k <= l1[:, None])) | ((k >= f2[:, None]) & (k <= l2[:, None]))
    assert torch.equal(expanded, _dense(group, seg, pos, window))


@pytest.mark.parametrize("window", [None, 7, 64])
@pytest.mark.parametrize("seed", range(4))
def test_flex_block_mask_matches_dense_attention(seed, window):
    group, seg, pos = _random_row(seed, pad=3)
    length = len(group)
    padded = length + (-length % FLEX_TILE)
    torch.manual_seed(seed)
    q = torch.randn(1, 4, padded, 16)
    k = torch.randn(1, 2, padded, 16)
    v = torch.randn(1, 2, padded, 16)
    mask = runs_block_mask(key_runs(group, seg, pos, window), padded)
    flex = flex_attention(q, k, v, block_mask=mask, scale=1.0, enable_gqa=True)[:, :, :length]
    reference = _sdpa(
        q[:, :, :length], k[:, :, :length], v[:, :, :length], _dense(group, seg, pos, window)[None, None], 1.0
    )
    real = group != PAD_GROUP
    torch.testing.assert_close(flex[:, :, real], reference[:, :, real], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("seed", range(6))
def test_per_group_global_matches_dense_attention(seed):
    group, seg, pos = _random_row(seed, pad=4)
    length = len(group)
    torch.manual_seed(seed)
    q, k, v = torch.randn(1, 4, length, 16), torch.randn(1, 1, length, 16), torch.randn(1, 1, length, 16)
    layout = SpanLayout(group[None], seg[None], pos[None])
    grouped = _per_group_global(layout, q, k, v, 1.0)
    reference = _sdpa(q, k, v, layout.dense_mask(None), 1.0)
    real = group != PAD_GROUP
    torch.testing.assert_close(grouped[:, :, real], reference[:, :, real], atol=1e-5, rtol=1e-4)


def test_the_largest_group_counts_its_prefix_and_question_blocks_and_skips_padding():
    group = torch.tensor([[0] * 5 + [0] * 4 + [1] * 8 + [PAD_GROUP] * 3])
    seg = torch.tensor([[0] * 5 + [1] * 2 + [2] * 2 + [0] * 6 + [1] * 2 + [0] * 3])
    pos = torch.zeros_like(seg)
    assert SpanLayout(group, seg, pos).largest_group() == 9


def test_the_checkpoint_policy_keeps_sdpa_outputs_and_recomputes_everything_else():
    aten = torch.ops.aten
    for name in ("_scaled_dot_product_efficient_attention", "_scaled_dot_product_flash_attention"):
        assert _save_attention_outputs(None, getattr(aten, name).default) == CheckpointPolicy.MUST_SAVE
    for op in (aten.mm.default, aten.add.Tensor, aten.silu.default):
        assert _save_attention_outputs(None, op) == CheckpointPolicy.PREFER_RECOMPUTE


class _Dispatches(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.counts = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.counts[func] = self.counts.get(func, 0) + 1
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("context_fn, attention_runs", [(None, 2), (attention_saving_context, 1)])
def test_a_checkpoint_replays_attention_only_without_the_saving_context(context_fn, attention_runs):
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 2, 16, 8, requires_grad=True) for _ in range(3))
    kwargs = {} if context_fn is None else {"context_fn": context_fn}
    with _Dispatches() as seen:
        checkpoint(
            lambda a, b, c: F.scaled_dot_product_attention(a, b, c, is_causal=True).sin().sin().sum(),
            q,
            k,
            v,
            use_reentrant=False,
            **kwargs,
        ).backward()
    attention = torch.ops.aten._scaled_dot_product_flash_attention_for_cpu.default
    assert seen.counts[attention] == attention_runs
    assert seen.counts[torch.ops.aten.sin.default] == 3, "an op the policy does not keep is replayed in backward"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
