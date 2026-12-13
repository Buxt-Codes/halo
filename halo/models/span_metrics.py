"""Decoding and metrics of span extraction: spans from channel probabilities, per-question statistics, and the
aggregates the evaluation reports (token and span F1, zero-span correctness, abstain ranking and calibration)."""

import numpy as np
import torch

from halo.models.span_loss import span_targets

CALIBRATION_BINS = 10
DECODE_FLOOR = 0.05


def decode_spans(inside: np.ndarray, begin: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    """Inclusive spans over one question's document tokens: runs of ``inside > threshold``, split wherever ``begin``
    exceeds it, so touching spans stay separate."""
    on = inside > threshold
    starts = on & (~np.concatenate([[False], on[:-1]]) | (begin > threshold))
    ends = on & (~np.concatenate([on[1:], [False]]) | np.concatenate([begin[1:] > threshold, [False]]))
    return list(zip(np.flatnonzero(starts).tolist(), np.flatnonzero(ends).tolist(), strict=True))


def decode_threshold(inside: np.ndarray, peak_ratio: float) -> float:
    """The cut one question decodes at: ``peak_ratio`` of its strongest inside probability, never under
    ``DECODE_FLOOR``. A fixed cut leaves empty the questions the span head is unsure of but the answerable head is not."""
    return max(DECODE_FLOOR, peak_ratio * float(inside.max())) if len(inside) else DECODE_FLOOR


def span_mask(spans: list[tuple[int, int]], length: int) -> np.ndarray:
    mask = np.zeros(length, dtype=bool)
    for start, end in spans:
        mask[start : end + 1] = True
    return mask


def f1(overlap: int, predicted: int, gold: int) -> float:
    return 1.0 if predicted + gold == 0 else 2 * overlap / (predicted + gold)


def question_record(
    inside: np.ndarray,
    begin: np.ndarray,
    gold_inside: np.ndarray,
    gold_begin: np.ndarray,
    answerable_probability: float,
    confidence_cumulative: float,
    peak_ratio: float,
) -> dict[str, float]:
    """One question's statistics from its document-token channels; ``inside`` and ``begin`` are probabilities."""
    predicted = decode_spans(inside, begin, decode_threshold(inside, peak_ratio))
    gold = decode_spans(gold_inside, gold_begin, 0.5)
    predicted_mask, gold_mask = span_mask(predicted, len(inside)), gold_inside > 0.5
    token_f1 = f1(int((predicted_mask & gold_mask).sum()), int(predicted_mask.sum()), int(gold_mask.sum()))
    return {
        "answerable": float(bool(gold)),
        "answerable_probability": answerable_probability,
        "token_f1": token_f1,
        "exact_span": float(predicted == gold),
        "span_f1": f1(len(set(predicted) & set(gold)), len(predicted), len(gold)),
        "empty": float(not predicted),
        "max_inside": float(inside.max()) if len(inside) else 0.0,
        "confidence_high_probability": confidence_cumulative,
        "confidence_correct": float(token_f1 >= 0.5),
    }


def batch_question_records(
    outputs: dict[str, torch.Tensor], batch: dict[str, torch.Tensor], peak_ratio: float, rows: int | None = None
) -> list[dict[str, float]]:
    """One record per question of the first ``rows`` rows of a scored batch, from one read back of its windows."""
    gold_inside, gold_begin = span_targets(batch, outputs["inside"].shape[-1])
    fetched = {
        "inside": torch.sigmoid(outputs["inside"]),
        "begin": torch.sigmoid(outputs["begin"]),
        "gold_inside": gold_inside,
        "gold_begin": gold_begin,
        "answerable": torch.sigmoid(outputs["answerable"]),
        "confidence": torch.sigmoid(outputs["confidence"][..., 0]),
        "length": batch["question_doc_length"],
        "valid": batch["question_index"] >= 0,
    }
    host = {name: value[:rows].float().cpu().numpy() for name, value in fetched.items()}
    records = []
    for row, question in zip(*np.nonzero(host["valid"]), strict=True):
        n = int(host["length"][row, question])
        records.append(
            question_record(
                host["inside"][row, question, :n],
                host["begin"][row, question, :n],
                host["gold_inside"][row, question, :n],
                host["gold_begin"][row, question, :n],
                float(host["answerable"][row, question]),
                float(host["confidence"][row, question]),
                peak_ratio,
            )
        )
    return records


def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    """Rank AUROC (Mann-Whitney), ties at their average rank."""
    n_positive, n_negative = int(positive.sum()), int((~positive).sum())
    if n_positive == 0 or n_negative == 0:
        return float("nan")
    order = np.argsort(score, kind="stable")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    for value in np.unique(score):
        tied = score == value
        if tied.sum() > 1:
            ranks[tied] = ranks[tied].mean()
    return float((ranks[positive].sum() - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative))


def expected_calibration_error(probability: np.ndarray, correct: np.ndarray) -> float:
    if len(probability) == 0:
        return float("nan")
    edges = np.linspace(0, 1, CALIBRATION_BINS + 1)
    error = 0.0
    for i in range(CALIBRATION_BINS):
        inside = (probability > edges[i]) & (probability <= edges[i + 1]) if i else (probability <= edges[1])
        if inside.any():
            error += inside.mean() * abs(probability[inside].mean() - correct[inside].mean())
    return float(error)


def aggregate(records: list[dict[str, float]], answer_threshold: float) -> dict[str, float]:
    """The evaluation's metrics over every question's record."""
    if not records:
        return {}

    def column(name: str) -> np.ndarray:
        return np.array([r[name] for r in records])

    answerable = column("answerable").astype(bool)
    probability = column("answerable_probability")
    empty, token_f1 = column("empty"), column("token_f1")
    abstain_hit = probability < answer_threshold
    gated_empty = np.where(abstain_hit, 1.0, empty)
    true_positive = float((abstain_hit & ~answerable).sum())
    false_positive = float((abstain_hit & answerable).sum())
    false_negative = float((~abstain_hit & ~answerable).sum())

    def mean(values: np.ndarray) -> float:
        return float(np.mean(values)) if len(values) else float("nan")

    return {
        "score": mean(np.where(abstain_hit, (~answerable).astype(float), token_f1)),
        "token_f1": mean(token_f1[answerable]),
        "exact_span": mean(column("exact_span")[answerable]),
        "span_f1": mean(column("span_f1")[answerable]),
        "empty_on_answerable": mean(empty[answerable]),
        "zero_span_correct": mean(empty[~answerable]),
        "zero_span_correct_gated": mean(gated_empty[~answerable]),
        "abstain_auroc": auroc(1 - probability, ~answerable),
        "abstain_f1": (
            2 * true_positive / (2 * true_positive + false_positive + false_negative)
            if true_positive + false_positive + false_negative
            else 1.0
        ),
        "abstain_ece": expected_calibration_error(probability, answerable.astype(float)),
        "confidence_ece": expected_calibration_error(
            column("confidence_high_probability")[answerable], column("confidence_correct")[answerable]
        ),
        "questions": float(len(records)),
    }
