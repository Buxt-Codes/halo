"""Heads for question-conditioned span extraction over packed rows.

``ScoreHeads`` scores each question against its document tokens (``inside``, ``begin``), plus answerable and CORAL
confidence logits. The question follows the document, so the head carries the interaction: a biaffine readout match and
a cross-attention of document tokens, which first attend bidirectionally across their group, over the question's tokens."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

MASKED_LOGIT = -1e4
NUM_CONFIDENCE_LEVELS = 3
STAT_SCALE = 8.0
# Question-token pairs one chunk scores at once; a chunk is recomputed in the backward, so the score tensors of a long
# row never coexist.
CHUNK_PAIRS = 1 << 17
# Questions one chunk scores at most, since each gathers its question tokens' states whatever its document's length.
CHUNK_QUESTIONS = 256
# Last tokens of a question block the document tokens cross-attend over, and the head count shared by the document
# self-attention and that cross-attention, and the rotary base.
QUESTION_WINDOW = 96
ATTENTION_HEADS = 4
ROTARY_BASE = 10000.0


def rotate(x: torch.Tensor) -> torch.Tensor:
    """Rotary embedding of ``[1, H, S, D]`` by token position within the span."""
    half = x.shape[-1] // 2
    angle = torch.arange(x.shape[2], device=x.device, dtype=torch.float64)[:, None] * ROTARY_BASE ** (
        -torch.arange(half, device=x.device, dtype=torch.float64) / half
    )
    cos, sin = angle.cos().float(), angle.sin().float()
    return torch.cat([x[..., :half] * cos - x[..., half:] * sin, x[..., half:] * cos + x[..., :half] * sin], -1)


def rms_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


class FloatLayerNorm(nn.LayerNorm):
    """LayerNorm in fp32 whatever the parameter dtype, so FSDP2's bf16 parameters meet fp32 activations."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x.float(), self.normalized_shape, self.weight.float(), self.bias.float(), self.eps)


class ScaledLinear(nn.Module):
    """``y = x (scale * raw)^T + scale * bias``. Adam moves ``raw`` by the learning rate, so the effective weight moves
    ``scale`` times faster: freshly initialised heads learn at a higher rate than the pretrained backbone, under the one
    learning rate the optimizer builder gives every parameter. Not an ``nn.Linear``, whose weights ``post_init`` would
    redraw; its values come from ``Gemma4ForSpanExtraction._init_weights``, which transformers skips for loaded
    tensors."""

    def __init__(self, width_in: int, width_out: int, scale: float):
        super().__init__()
        self.scale = scale
        self.weight = nn.Parameter(torch.empty(width_out, width_in))
        self.bias = nn.Parameter(torch.empty(width_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x.float(), self.weight.float() * self.scale, self.bias.float() * self.scale)


def projection(width_in: int, width: int, width_out: int, scale: float) -> nn.Sequential:
    return nn.Sequential(
        FloatLayerNorm(width_in),
        ScaledLinear(width_in, width, scale),
        nn.GELU(),
        ScaledLinear(width, width_out, scale),
    )


def _chunks(lengths: list[int]) -> list[tuple[int, int, int]]:
    """Runs ``(first, last, width)`` of consecutive questions, each padded to its own longest document and holding at
    most ``CHUNK_PAIRS`` question-token pairs and ``CHUNK_QUESTIONS`` questions."""
    runs, first, width = [], 0, 1
    for index, length in enumerate(lengths):
        if index > first and (
            index - first == CHUNK_QUESTIONS or (index - first + 1) * max(width, length) > CHUNK_PAIRS
        ):
            runs.append((first, index, width))
            first, width = index, 1
        width = max(width, length)
    runs.append((first, len(lengths), width))
    return runs


class LayerMix(nn.Module):
    """Scalar mix over selected layers, each RMS-normalised first: the residual norm grows with depth and would let the
    last layers dominate."""

    def __init__(self, num_layers: int):
        super().__init__()
        self.weights = nn.Parameter(torch.empty(num_layers))
        self.gain = nn.Parameter(torch.empty(1))

    def forward(self, hidden_states: list[torch.Tensor]) -> torch.Tensor:
        weights = torch.softmax(self.weights, 0)
        return self.gain * sum(w * rms_normalize(h) for w, h in zip(weights, hidden_states, strict=True))


class ScoreHeads(nn.Module):
    """Biaffine span scorer plus abstain and confidence heads. The abstain and confidence heads read the span head's
    evidence detached, so their gradients never rewrite the span scorer."""

    def __init__(self, hidden_size: int, head_width: int = 256, num_mixed_layers: int = 4, lr_scale: float = 20.0):
        super().__init__()
        self.head_width = head_width
        self.lr_scale = lr_scale
        self.mix = LayerMix(num_mixed_layers)
        self.doc_projection = projection(hidden_size, head_width, head_width, lr_scale)
        self.question_projection = projection(hidden_size, head_width, head_width, lr_scale)
        self.biaffine = nn.Parameter(torch.empty(2, head_width + 1, head_width + 1))
        self.attention_norm = FloatLayerNorm(head_width)
        self.attention_qkv = ScaledLinear(head_width, 3 * head_width, lr_scale)
        self.attention_out = ScaledLinear(head_width, head_width, lr_scale)
        self.cross_norm = FloatLayerNorm(hidden_size)
        self.cross_key_value = ScaledLinear(hidden_size, 2 * head_width, lr_scale)
        self.cross_query = ScaledLinear(head_width, head_width, lr_scale)
        self.interaction_doc = ScaledLinear(head_width, head_width, lr_scale)
        self.interaction_bias = nn.Parameter(torch.empty(head_width))
        self.interaction_out = ScaledLinear(head_width, 2, lr_scale)
        evidence_width = 2 * head_width + 4
        self.abstain_question = projection(hidden_size, head_width, head_width, lr_scale)
        self.abstain_out = projection(evidence_width, head_width, 1, lr_scale)
        self.confidence_question = projection(hidden_size, head_width, head_width, lr_scale)
        self.confidence_score = projection(evidence_width, head_width, 1, lr_scale)
        self.confidence_first = nn.Parameter(torch.empty(()))
        self.confidence_gaps = nn.Parameter(torch.empty(NUM_CONFIDENCE_LEVELS - 2))
        self.register_buffer("confidence_temperature", torch.empty(1))

    def forward(
        self,
        layer_states: list[torch.Tensor],
        question_index: torch.Tensor,
        doc_start: torch.Tensor,
        doc_length: torch.Tensor,
        group_ids: torch.Tensor,
        segment_ids: torch.Tensor,
        prefix_spans: list[list[tuple[int, int]]],
    ) -> dict[str, torch.Tensor]:
        """``layer_states``: ``[B, L, D]`` each. ``question_index``: ``[B, Q]`` token index of every readout token, ``-1``
        on a padded question. ``doc_start`` and ``doc_length``: ``[B, Q]``, the contiguous document tokens each question
        scores. ``group_ids`` and ``segment_ids``: ``[B, L]``, the row layout, which bounds a question's block.
        ``prefix_spans``: per row, each group's ``(start, end)`` prefix, the tokens its documents attend across. Logits
        come back over that window, ``[B, Q, W]`` with ``W`` the longest window."""
        with torch.autocast(layer_states[0].device.type, enabled=False):
            return self._forward(
                layer_states, question_index, doc_start, doc_length, group_ids, segment_ids, prefix_spans
            )

    def _question_window(self, question_index, group_ids, segment_ids):
        """``[B, Q, QUESTION_WINDOW]`` token indices of each question's own block, the last ``QUESTION_WINDOW`` when the
        block is longer, and the mask of real tokens in it."""
        readout = question_index.clamp(min=0)
        raw = readout[..., None] + torch.arange(1 - QUESTION_WINDOW, 1, device=question_index.device)
        index = raw.clamp(min=0)

        def layout(ids):
            return ids.gather(1, index.flatten(1)).view_as(index)

        own = (layout(group_ids) == group_ids.gather(1, readout)[..., None]) & (
            layout(segment_ids) == segment_ids.gather(1, readout)[..., None]
        )
        return index, own & (raw >= 0) & (question_index >= 0)[..., None]

    def _document_attention(self, doc, prefix_spans):
        """``doc`` plus one non-causal self-attention layer over each group's prefix, no token seeing another group's."""
        update = torch.zeros_like(doc)
        for row, spans in enumerate(prefix_spans):
            for start, end in spans:
                x = self.attention_norm(doc[row : row + 1, start:end])
                q, k, v = (
                    t.view(1, end - start, ATTENTION_HEADS, -1).transpose(1, 2)
                    for t in self.attention_qkv(x).chunk(3, -1)
                )
                attended = F.scaled_dot_product_attention(rotate(q), rotate(k), v)
                update[row, start:end] = self.attention_out(attended.transpose(1, 2).flatten(2))[0]
        return doc + update

    def _forward(self, layer_states, question_index, doc_start, doc_length, group_ids, segment_ids, prefix_spans):
        mixed = self.mix(layer_states)
        gather_at = question_index.clamp(min=0)[..., None].expand(-1, -1, mixed.shape[-1])
        question_states = mixed.gather(1, gather_at)
        doc = self._document_attention(self.doc_projection(mixed), prefix_spans)
        window_index, window_member = self._question_window(question_index, group_ids, segment_ids)
        features = torch.cat([doc, self.interaction_doc(doc), self.cross_query(doc)], -1)
        question = self.question_projection(question_states)
        ones = question.new_ones(*question.shape[:-1], 1)
        question_biaffine = torch.einsum(
            "bqh,chk->bqck", torch.cat([question, ones], -1), self.biaffine.float() * self.lr_scale
        )
        valid = question_index >= 0
        doc_length = doc_length * valid
        lengths = doc_length.amax(0).tolist()
        width = max([1, *lengths])
        parts = []
        for first, last, chunk_width in _chunks(lengths):
            window = slice(first, last)
            args = (
                mixed,
                features,
                question_biaffine[:, window],
                window_index[:, window],
                window_member[:, window],
                doc_start[:, window],
                doc_length[:, window],
                chunk_width,
            )
            inside, begin_logits, evidence, stats = checkpoint(self._score_chunk, *args, use_reentrant=False)
            pad = (0, width - chunk_width)
            parts.append(
                (F.pad(inside, pad, value=MASKED_LOGIT), F.pad(begin_logits, pad, value=MASKED_LOGIT), evidence, stats)
            )
        inside, begin_logits, evidence, stats = (torch.cat(tensors, 1) for tensors in zip(*parts, strict=True))
        evidence, stats = evidence.detach(), torch.tanh(stats.detach() / STAT_SCALE)
        answerable = self.abstain_out(torch.cat([self.abstain_question(question_states), evidence, stats], -1))
        score = self.confidence_score(torch.cat([self.confidence_question(question_states), evidence, stats], -1))
        offsets = self.confidence_first.float() - torch.cat(
            [torch.zeros(1, device=score.device), torch.cumsum(F.softplus(self.confidence_gaps.float()), 0)]
        )
        window = torch.arange(width, device=inside.device)
        return {
            "inside": inside,
            "begin": begin_logits,
            "answerable": answerable.squeeze(-1),
            "confidence": (score + offsets) / self.confidence_temperature.float(),
            "doc_mask": window < doc_length[..., None],
        }

    def _score_chunk(self, mixed, features, question_biaffine, window_index, member, start, length, width):
        """Inside and begin logits over each question's window, its evidence vector and its four summary statistics."""
        batch, count = start.shape
        states = mixed.gather(1, window_index.flatten(1)[..., None].expand(-1, -1, mixed.shape[-1]))
        keys, values = self.cross_key_value(self.cross_norm(states.view(*window_index.shape, -1))).chunk(2, -1)
        split = (*window_index.shape, ATTENTION_HEADS, self.head_width // ATTENTION_HEADS)
        keys, values = keys.reshape(split), values.reshape(split)
        window = torch.arange(width, device=features.device)
        index = (start[..., None] + window).clamp(max=features.shape[1] - 1)
        rows = torch.arange(batch, device=features.device)[:, None, None]
        gathered = features[rows, index]
        tokens = gathered[..., : self.head_width]
        interaction = gathered[..., self.head_width : 2 * self.head_width]
        queries = gathered[..., 2 * self.head_width :].reshape(batch, count, width, *keys.shape[-2:])
        tokens = torch.cat([tokens, tokens.new_ones(*tokens.shape[:-1], 1)], -1)
        match = torch.einsum("bqwhd,bqkhd->bqwhk", queries, keys) / math.sqrt(keys.shape[-1])
        weights = match.masked_fill(~member[:, :, None, None, :], MASKED_LOGIT).softmax(-1)
        attended = torch.einsum("bqwhk,bqkhd->bqwhd", weights, values).flatten(-2)
        hidden = F.gelu(attended + interaction + self.interaction_bias.float() * self.lr_scale)
        scores = torch.einsum("bqck,bqwk->bqcw", question_biaffine, tokens) / math.sqrt(self.head_width)
        scores = scores + self.interaction_out(hidden).permute(0, 1, 3, 2)
        mask = window < length[..., None]
        inside = scores[:, :, 0].masked_fill(~mask, MASKED_LOGIT)
        begin = scores[:, :, 1].masked_fill(~mask, MASKED_LOGIT)
        evidence = torch.einsum("bqw,bqwh->bqh", torch.softmax(inside, -1) * mask, tokens[..., :-1])
        stats = torch.stack(
            [
                inside.max(-1).values,
                torch.logsumexp(inside, -1) - torch.log(length.clamp(min=1).float()),
                begin.max(-1).values,
                torch.log1p((inside > 0).sum(-1).float()),
            ],
            -1,
        )
        return inside, begin, evidence, stats
