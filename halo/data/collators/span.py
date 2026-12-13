"""Span extraction collator: packed rows padded to the batch's longest row, per-question and per-span lists padded
to the batch's largest."""

from typing import Any

import torch

from halo.models.attention.span_attention import PAD_GROUP

TOKEN_FIELDS = {"input_ids": 0, "position_ids": 0, "group_ids": PAD_GROUP, "segment_ids": 0}
QUESTION_FIELDS = {"question_index": -1, "question_doc_start": 0, "question_doc_length": 0, "question_answerable": 0}
SPAN_FIELDS = {"span_question": -1, "span_start": -1, "span_end": -1}
# The fields ``Gemma4ForSpanExtraction.forward`` takes; the rest are targets.
MODEL_INPUTS = (*TOKEN_FIELDS, "question_index", "question_doc_start", "question_doc_length")


def _padded(rows: list[list[int]], fill: int, dtype: torch.dtype) -> torch.Tensor:
    width = max(1, max(len(row) for row in rows))
    out = torch.full((len(rows), width), fill, dtype=dtype)
    for i, row in enumerate(rows):
        if row:
            out[i, : len(row)] = torch.tensor(row, dtype=dtype)
    return out


class SpanCollator:
    """A batch of packed rows as the tensors ``Gemma4ForSpanExtraction`` and the span objective take."""

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        return {
            name: _padded([feature[name] for feature in features], fill, torch.long)
            for name, fill in {**TOKEN_FIELDS, **QUESTION_FIELDS, **SPAN_FIELDS}.items()
        }
