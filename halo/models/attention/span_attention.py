"""Shared-document attention for span extraction rows: a row packs groups, each a prefix (system prompt and one
document) then question blocks, and a question token sees its group's prefix and its own block, causally, never a
sibling block or another group. Sliding layers run on FlexAttention block masks built from per-query key runs, wide-head
global layers on per-group SDPA, and anything else on a dense mask of the same rule, which the tests use as reference."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask
from torch.utils.checkpoint import CheckpointPolicy, create_selective_checkpoint_contexts
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.models.attention.layout import attention_calls
from halo.models.attention.sdpa_flex_sliding import FLEX_MIN_HEAD_DIM, block_sparse_attention
from halo.models.attention.selection import FLASH_MAX_HEAD_DIM

logger = logging.getLogger(__name__)

SPAN_ATTENTION = "span_shared_doc"
PAD_GROUP = -1
# FlexAttention's block-sparsity tile, which the rows are padded to.
FLEX_TILE = 128


_SAVED_ATTENTION = frozenset(
    getattr(torch.ops.aten, name).default
    for name in (
        "_scaled_dot_product_efficient_attention",
        "_scaled_dot_product_flash_attention",
        "_scaled_dot_product_flash_attention_for_cpu",
        "_scaled_dot_product_cudnn_attention",
    )
)


# FlexAttention at head_dim 512 fits only with these tiles and one stage, and only above ~200 KB of shared memory per
# block (SM90): 127 TFLOPs forward on an H100 against 46 for the memory-efficient SDPA kernel.
GLOBAL_FLEX_HEAD_DIM = 512
GLOBAL_FLEX_SHARED_MEMORY = 200_000
# Past this group length SDPA is faster, as the checkpoint keeps its output and replays only flex's.
GLOBAL_FLEX_MAX_GROUP = 16384
GLOBAL_FLEX_TILES = {
    "BLOCK_M": 64,
    "BLOCK_N": 64,
    "num_stages": 1,
    "num_warps": 8,
    "BLOCK_M1": 32,
    "BLOCK_N1": 32,
    "BLOCK_M2": 32,
    "BLOCK_N2": 32,
}


def supports_global_flex(head_dim: int, value_dim: int, dtype: torch.dtype) -> bool:
    return (
        torch.cuda.is_available()
        and head_dim == value_dim == GLOBAL_FLEX_HEAD_DIM
        and dtype in (torch.bfloat16, torch.float16)
        and torch.cuda.get_device_properties().shared_memory_per_block_optin >= GLOBAL_FLEX_SHARED_MEMORY
    )


def _save_attention_outputs(ctx, op, *args, **kwargs):
    return CheckpointPolicy.MUST_SAVE if op in _SAVED_ATTENTION else CheckpointPolicy.PREFER_RECOMPUTE


def attention_saving_context():
    """``context_fn`` of a non-reentrant checkpoint: the recompute reuses every SDPA output (a global layer's, the
    costliest part to replay at 32k tokens and a few hundred MiB to keep) and recomputes the rest."""
    return create_selective_checkpoint_contexts(_save_attention_outputs)


def allowed_pairs(group, seg, pos, q_idx, k_idx, window: int | None):
    """The rule, on broadcastable index tensors; ``group``, ``seg`` and ``pos`` are ``[L]`` for one row, with ``group``
    ``-1`` on padding, ``seg`` ``0`` on a prefix and ``k`` on the ``k``-th question block, and ``pos`` restarting at
    the prefix length for every block. A padding token sees only itself, so no softmax row is empty."""
    real = group[q_idx] != PAD_GROUP
    sees = (group[q_idx] == group[k_idx]) & ((seg[k_idx] == 0) | (seg[k_idx] == seg[q_idx])) & (k_idx <= q_idx)
    if window is not None:
        sees = sees & ((pos[q_idx] - pos[k_idx]) < window)
    return (real & sees) | (~real & (q_idx == k_idx))


def key_runs(group: torch.Tensor, seg: torch.Tensor, pos: torch.Tensor, window: int | None):
    """Per query ``[L]`` int32 bounds ``(first1, last1, first2, last2)`` of its two key runs, inclusive; the second run
    is empty (``first2 > last2``) on a prefix token and on padding, which sees itself in the first."""
    length = group.shape[0]
    idx = torch.arange(length, device=group.device)
    new_group = group != torch.cat([group.new_full((1,), -2), group[:-1]])
    group_start = torch.cummax(torch.where(new_group, idx, 0), 0).values
    new_block = (seg > 0) & (new_group | (seg != torch.cat([seg.new_full((1,), -1), seg[:-1]])))
    block_start = torch.cummax(torch.where(new_block, idx, 0), 0).values
    prefix_len = pos[block_start]
    reach = pos - (window - 1) if window is not None else torch.zeros_like(pos)
    real, in_block = group != PAD_GROUP, (seg > 0) & (group != PAD_GROUP)
    first1 = torch.where(real, group_start + reach.clamp(min=0), idx)
    last1 = torch.where(in_block, group_start + prefix_len - 1, idx)
    first2 = torch.where(
        in_block, torch.maximum(block_start, idx - (window - 1) if window is not None else block_start), length + 1
    )
    last2 = torch.where(in_block, idx, -1)
    return tuple(t.to(torch.int32) for t in (first1, last1, first2, last2))


def runs_block_mask(runs, padded: int) -> BlockMask:
    """A block mask for queries whose keys are the union of two runs. A tile is full when every query covers it with
    one run, so a tile split between the two runs is partial and gets the mask function."""
    pad = padded - runs[0].shape[0]
    first1, last1, first2, last2 = (
        F.pad(t, (0, pad), value=value) for t, value in zip(runs, (padded, -1, padded, -1), strict=True)
    )
    starts = torch.arange(0, padded, FLEX_TILE, device=first1.device, dtype=torch.int32)
    ends = starts + FLEX_TILE - 1

    def tile(t: torch.Tensor) -> torch.Tensor:
        return t.view(-1, FLEX_TILE)

    def covers(first: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
        return (tile(first).amax(1)[:, None] <= starts) & (tile(last).amin(1)[:, None] >= ends)

    def touches(first: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
        return (tile(first).amin(1)[:, None] <= ends) & (tile(last).amax(1)[:, None] >= starts)

    full = covers(first1, last1) | covers(first2, last2)
    partial = (touches(first1, last1) | touches(first2, last2)) & ~full

    def blocks(selected: torch.Tensor):
        counts = selected.sum(dim=-1, dtype=torch.int32)
        indices = torch.argsort(selected.to(torch.int8), dim=-1, descending=True, stable=True).to(torch.int32)
        return counts[None, None], indices[None, None]

    def mask_mod(_b, _h, q_idx, kv_idx):
        return ((kv_idx >= first1[q_idx]) & (kv_idx <= last1[q_idx])) | (
            (kv_idx >= first2[q_idx]) & (kv_idx <= last2[q_idx])
        )

    return BlockMask.from_kv_blocks(
        *blocks(partial), *blocks(full), BLOCK_SIZE=FLEX_TILE, mask_mod=mask_mod, seq_lengths=(padded, padded)
    )


@dataclass
class GroupSpan:
    """One group of a row: ``[start, prefix_end)`` is the prefix, each ``(begin, end)`` of ``blocks`` a question block."""

    start: int
    prefix_end: int
    blocks: list[tuple[int, int]]


@dataclass
class SpanLayout:
    """The three per-token tensors of a batch, ``[B, L]``, plus what is derived from them once per forward."""

    group: torch.Tensor
    seg: torch.Tensor
    pos: torch.Tensor
    _spans: list[list[GroupSpan]] | None = field(default=None, repr=False)
    _block_masks: dict = field(default_factory=dict, repr=False)

    @property
    def batch(self) -> int:
        return self.group.shape[0]

    @property
    def length(self) -> int:
        return self.group.shape[1]

    def to(self, device: torch.device) -> SpanLayout:
        return SpanLayout(self.group.to(device), self.seg.to(device), self.pos.to(device))

    # transformers slices a mask by ``logits_to_keep`` before its KV-shared layers; every query is kept here.
    def __getitem__(self, _):
        return self

    def group_spans(self) -> list[list[GroupSpan]]:
        """Per row, the groups in order. One host sync per forward, on the indices where a group or block starts."""
        if self._spans is None:
            self._spans = [self._row_spans(b) for b in range(self.batch)]
        return self._spans

    def largest_group(self) -> int:
        """Tokens of the longest group (prefix and question blocks) in any row."""
        return max(
            (span.blocks[-1][1] if span.blocks else span.prefix_end) - span.start
            for spans in self.group_spans()
            for span in spans
        )

    def _row_spans(self, row: int) -> list[GroupSpan]:
        group, seg = self.group[row], self.seg[row]
        change = (group[1:] != group[:-1]) | (seg[1:] != seg[:-1])
        cuts = [0, *(torch.nonzero(change).flatten() + 1).tolist(), self.length]
        group_ids, seg_ids = group[cuts[:-1]].tolist(), seg[cuts[:-1]].tolist()
        spans: list[GroupSpan] = []
        for begin, end, g, s in zip(cuts[:-1], cuts[1:], group_ids, seg_ids, strict=True):
            if g == PAD_GROUP:
                continue
            if s == 0:
                spans.append(GroupSpan(begin, end, []))
            else:
                spans[-1].blocks.append((begin, end))
        return spans

    def dense_mask(self, window: int | None) -> torch.Tensor:
        """``[B, 1, L, L]`` bool: the reference mask, and the SDPA fallback."""
        idx = torch.arange(self.length, device=self.group.device)
        rows = [
            allowed_pairs(self.group[b], self.seg[b], self.pos[b], idx[:, None], idx[None, :], window)
            for b in range(self.batch)
        ]
        return torch.stack(rows)[:, None]

    def row_block_masks(self, window: int | None) -> list[BlockMask]:
        """One block mask per row, over the row padded to whole tiles."""
        if window not in self._block_masks:
            padded = self.length + (-self.length % FLEX_TILE)
            self._block_masks[window] = [
                runs_block_mask(key_runs(self.group[b], self.seg[b], self.pos[b], window), padded)
                for b in range(self.batch)
            ]
        return self._block_masks[window]


def span_masks(layout: SpanLayout) -> dict[str, SpanLayout]:
    """What ``Gemma4TextModel`` takes as a precomputed mask mapping: one entry per layer type, both the layout, since
    the window rides in the attention call."""
    return {"full_attention": layout, "sliding_attention": layout}


def _sdpa(query, key, value, mask, scaling, is_causal=False):
    groups = query.shape[1] // key.shape[1]
    if groups > 1:
        key = key.repeat_interleave(groups, dim=1)
        value = value.repeat_interleave(groups, dim=1)
    return F.scaled_dot_product_attention(query, key, value, attn_mask=mask, scale=scaling, is_causal=is_causal)


def _question_visibility(prefix: int, seg: torch.Tensor) -> torch.Tensor:
    """``[Q, prefix + Q]`` for the ``Q`` question tokens of one group, ``seg`` their block ids: the whole prefix, and
    within the question tokens each block's own earlier tokens."""
    count = seg.shape[0]
    own = (seg[:, None] == seg[None, :]) & torch.ones(count, count, dtype=torch.bool, device=seg.device).tril()
    return torch.cat([torch.ones(count, prefix, dtype=torch.bool, device=seg.device), own], dim=1)


def _per_group_global(layout: SpanLayout, query, key, value, scaling):
    """``[B, H, S, D]``. Each group alone: the prefix causally, then every question token of the group in one call over
    the prefix and its own block."""
    heads = query.shape[1]
    rows = []
    for b, groups in enumerate(layout.group_spans()):
        pieces, cursor = [], 0
        for span in groups:
            if span.start > cursor:
                pieces.append(query.new_zeros(1, heads, span.start - cursor, value.shape[-1]))
            q, k, v = (t[b : b + 1, :, span.start : span.prefix_end] for t in (query, key, value))
            pieces.append(_sdpa(q, k, v, None, scaling, is_causal=True))
            cursor = span.prefix_end
            if span.blocks:
                end = span.blocks[-1][1]
                keys = torch.cat([k, key[b : b + 1, :, span.prefix_end : end]], dim=2)
                values = torch.cat([v, value[b : b + 1, :, span.prefix_end : end]], dim=2)
                mask = _question_visibility(k.shape[2], layout.seg[b, span.prefix_end : end])
                pieces.append(_sdpa(query[b : b + 1, :, span.prefix_end : end], keys, values, mask, scaling))
                cursor = end
        if cursor < query.shape[2]:
            pieces.append(query.new_zeros(1, heads, query.shape[2] - cursor, value.shape[-1]))
        rows.append(torch.cat(pieces, dim=2))
    return torch.cat(rows, dim=0)


def span_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: SpanLayout,
    dropout: float = 0.0,
    scaling: float | None = None,
    sliding_window: int | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """Returns ``[B, S, H, D]`` like every transformers attention function."""
    if not isinstance(attention_mask, SpanLayout):
        raise TypeError(f"{SPAN_ATTENTION} needs the SpanLayout mask mapping, got {type(attention_mask).__name__}")
    if dropout:
        raise ValueError(f"{SPAN_ATTENTION} runs without attention dropout")
    scale = query.shape[-1] ** -0.5 if scaling is None else scaling
    layout = attention_mask
    flex_fits = min(query.shape[-1], value.shape[-1]) >= FLEX_MIN_HEAD_DIM and query.shape[-1] <= FLASH_MAX_HEAD_DIM
    if sliding_window is not None and query.is_cuda and flex_fits:
        return block_sparse_attention(query, key, value, layout.row_block_masks(sliding_window), scale), None
    if sliding_window is None and query.is_cuda:
        if (
            supports_global_flex(query.shape[-1], value.shape[-1], query.dtype)
            and layout.largest_group() <= GLOBAL_FLEX_MAX_GROUP
        ):
            return block_sparse_attention(
                query, key, value, layout.row_block_masks(None), scale, GLOBAL_FLEX_TILES
            ), None
        out = _per_group_global(layout, query, key, value, scale)
    else:
        out = _sdpa(query, key, value, layout.dense_mask(sliding_window), scale)
    return out.transpose(1, 2).contiguous(), None


def _warm_layout(window: int | None) -> SpanLayout:
    """Two groups, the first with a prefix past the window and a tile so every tile class (full, partial, empty) appears."""
    prefix = (window or 2 * FLEX_TILE) + FLEX_TILE + 5
    group = [0] * (prefix + 14) + [1] * 45
    seg = [0] * prefix + [1] * 7 + [2] * 7 + [0] * 40 + [1] * 5
    pos = [*range(prefix), *range(prefix, prefix + 7), *range(prefix, prefix + 7), *range(40), *range(40, 45)]
    return SpanLayout(*(torch.tensor([t]) for t in (group, seg, pos)))


def warm_span_kernels(model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device) -> None:
    """Compile the training and forward-only FlexAttention graphs of every sliding call of ``model``, so no rank compiles
    one mid-run. Rank-local; the caller fences it."""
    calls = {
        call
        for call in attention_calls(model)
        if (
            call.window is not None
            and min(call.head_dim, call.v_head_dim) >= FLEX_MIN_HEAD_DIM
            and call.head_dim <= FLASH_MAX_HEAD_DIM
        )
        or (call.window is None and supports_global_flex(call.head_dim, call.v_head_dim, dtype))
    }
    for call in sorted(calls, key=str):
        layout = _warm_layout(call.window)
        masks = layout.to(device).row_block_masks(call.window)
        length = layout.length
        for records_grad in (True, False):
            q = torch.zeros(
                1, call.heads, length, call.head_dim, device=device, dtype=dtype, requires_grad=records_grad
            )
            k = torch.zeros(
                1, call.kv_heads, length, call.head_dim, device=device, dtype=dtype, requires_grad=records_grad
            )
            v = torch.zeros(
                1, call.kv_heads, length, call.v_head_dim, device=device, dtype=dtype, requires_grad=records_grad
            )
            tiles = GLOBAL_FLEX_TILES if call.window is None else None
            out = block_sparse_attention(q, k, v, masks, call.scaling, tiles)
            if records_grad:
                out.sum().backward()
    logger.info(
        f"Compiled the {SPAN_ATTENTION} FlexAttention kernels of {len(calls)} call(s) (training and forward-only)"
    )


def register_span_attention() -> str:
    if SPAN_ATTENTION not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(SPAN_ATTENTION, span_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(SPAN_ATTENTION, sdpa_mask)
        logger.info(f"Registered attention '{SPAN_ATTENTION}': shared-document layout for span extraction")
    return SPAN_ATTENTION
