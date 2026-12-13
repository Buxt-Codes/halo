"""The span-extraction objective over a packed batch.

Every term is a tensor and nothing reads one back to the host, so a step carries no sync. A question's inside/begin
loss is a per-token binary cross-entropy over its own document; a document past ``norm_tokens`` tokens counts as one of
``norm_tokens``, with its negative tokens scaled down, so long documents do not vanish from the gradient."""

from dataclasses import dataclass, fields

import torch
import torch.nn.functional as F

from halo.models.span_heads import MASKED_LOGIT

CONFIDENCE_EDGES = (0.5, 0.9)
# Non-gold tokens the listwise term competes gold against: the hardest ones, so it does not grow with document length.
PEAK_NEGATIVES = 64


@dataclass(frozen=True)
class SpanLossWeights:
    positive_weight: float = 3.0
    unanswerable_weight: float = 0.5
    begin_weight: float = 0.5
    none_weight: float = 0.2
    none_margin: float = 1.0
    peak_weight: float = 0.1
    fire_weight: float = 0.1
    fire_margin: float = 1.0
    abstain_weight: float = 0.5
    confidence_weight: float = 0.3
    norm_tokens: int = 1536
    boundary_tokens: int = 16

    @classmethod
    def from_args(cls, args) -> "SpanLossWeights":
        """The weights a training config (``SpanConfig``) sets, read field by field."""
        return cls(**{f.name: getattr(args, f.name) for f in fields(cls)})


def span_targets(batch: dict[str, torch.Tensor], width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Dense ``[B, Q, W]`` inside and begin targets over each question's document window, from the batch's compact spans
    (``-1`` on padded spans)."""
    questions, starts, ends = batch["span_question"], batch["span_start"], batch["span_end"]
    valid = questions >= 0
    owner = questions.clamp(min=0)
    window_start = batch["question_doc_start"].gather(1, owner)
    first, last = starts - window_start, ends - window_start
    tokens = torch.arange(width, device=starts.device)
    covered = (tokens >= first[..., None]) & (tokens <= last[..., None]) & valid[..., None]
    opens = (tokens == first[..., None]) & valid[..., None]
    target_rows = owner[..., None].expand(-1, -1, width)
    inside = torch.zeros(*batch["question_index"].shape, width, device=starts.device)
    begin = torch.zeros_like(inside)
    inside.scatter_add_(1, target_rows, covered.float())
    begin.scatter_add_(1, target_rows, opens.float())
    return (inside > 0).float(), (begin > 0).float()


def negative_weights(inside_target: torch.Tensor, negative_scale: torch.Tensor, boundary_tokens: int) -> torch.Tensor:
    """Per-token weight of a negative: ``negative_scale`` for the question, but 1 within ``boundary_tokens`` of gold, so
    scaling a long document's negatives down never loosens the span's edges."""
    near = F.max_pool1d(
        inside_target.flatten(0, 1)[:, None], 2 * boundary_tokens + 1, stride=1, padding=boundary_tokens
    ).view_as(inside_target)
    return torch.where(near > 0.5, 1.0, negative_scale[..., None])


def confidence_levels(predicted: torch.Tensor, gold: torch.Tensor, doc_mask: torch.Tensor) -> torch.Tensor:
    """0 low, 1 medium, 2 high: the token F1 of the model's own current prediction against gold, bucketed."""
    predicted, gold = predicted & doc_mask, (gold > 0.5) & doc_mask
    overlap = (predicted & gold).sum(-1).float()
    f1 = 2 * overlap / (predicted.sum(-1) + gold.sum(-1)).clamp(min=1)
    return (f1 >= CONFIDENCE_EDGES[0]).long() + (f1 >= CONFIDENCE_EDGES[1]).long()


def span_objective(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    weights: SpanLossWeights,
    none_scale: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The scalar loss and its detached parts. ``none_scale`` ramps the zero-span term from 0 to 1 early in training:
    at full weight from step one it collapses the head to saying nothing."""
    valid = batch["question_index"] >= 0
    answerable = batch["question_answerable"] > 0
    doc_mask = outputs["doc_mask"]
    inside_target, begin_target = span_targets(batch, doc_mask.shape[-1])

    question_weight = valid.float() * torch.where(answerable, 1.0, weights.unanswerable_weight)
    doc_tokens = doc_mask.sum(-1).float()
    negative_scale = (weights.norm_tokens / doc_tokens.clamp(min=1)).clamp(max=1.0)
    norm = (question_weight * doc_tokens.clamp(max=weights.norm_tokens)).sum().clamp(min=1)
    positive_weight = outputs["inside"].new_tensor(weights.positive_weight)
    negative_weight = negative_weights(inside_target, negative_scale, weights.boundary_tokens)

    def channel(logit: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        token_weight = question_weight[..., None] * doc_mask.float() * torch.where(target > 0.5, 1.0, negative_weight)
        bce = F.binary_cross_entropy_with_logits(logit, target, pos_weight=positive_weight, reduction="none")
        return (bce * token_weight).sum() / norm

    loss_inside = channel(outputs["inside"], inside_target)
    loss_begin = channel(outputs["begin"], begin_target)

    empty = valid & ~answerable
    max_inside = outputs["inside"].max(-1).values
    loss_none = (F.softplus(max_inside + weights.none_margin) * empty).sum() / empty.sum().clamp(min=1)

    gold = (inside_target > 0.5) & doc_mask
    located = valid & answerable & gold.any(-1)
    gold_logit = outputs["inside"].masked_fill(~gold, MASKED_LOGIT)
    rivals = outputs["inside"].masked_fill(gold | ~doc_mask, MASKED_LOGIT)
    rivals = rivals.topk(min(PEAK_NEGATIVES, rivals.shape[-1]), dim=-1).values
    contest = torch.cat([gold_logit, rivals], -1).logsumexp(-1)
    loss_peak = ((contest - gold_logit.logsumexp(-1)) * located).sum() / located.sum().clamp(min=1)
    loss_fire = (F.softplus(weights.fire_margin - gold_logit.max(-1).values) * located).sum()
    loss_fire = loss_fire / located.sum().clamp(min=1)

    logit = outputs["answerable"]
    loss_abstain = (F.binary_cross_entropy_with_logits(logit, answerable.float(), reduction="none") * valid).sum()
    loss_abstain = loss_abstain / valid.sum().clamp(min=1)

    level = confidence_levels(outputs["inside"].detach() > 0, inside_target, doc_mask)
    cumulative = outputs["confidence"]
    cumulative_target = (level[..., None] > torch.arange(cumulative.shape[-1], device=level.device)).float()
    scored = (valid & answerable)[..., None].float()
    loss_confidence = (
        F.binary_cross_entropy_with_logits(cumulative, cumulative_target, reduction="none") * scored
    ).sum() / scored.sum().clamp(min=1)

    total = (
        loss_inside
        + weights.begin_weight * loss_begin
        + weights.none_weight * none_scale * loss_none
        + weights.peak_weight * loss_peak
        + weights.fire_weight * loss_fire
        + weights.abstain_weight * loss_abstain
        + weights.confidence_weight * loss_confidence
    )
    parts = {
        "loss_inside": loss_inside.detach(),
        "loss_begin": loss_begin.detach(),
        "loss_none": loss_none.detach(),
        "loss_peak": loss_peak.detach(),
        "loss_fire": loss_fire.detach(),
        "loss_abstain": loss_abstain.detach(),
        "loss_confidence": loss_confidence.detach(),
        "questions": valid.sum().detach(),
    }
    return total, parts
