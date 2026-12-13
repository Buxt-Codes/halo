#!/usr/bin/env python
"""Records become packed rows that the collator, the model and the objective accept end to end."""

import pytest
import torch
from transformers.models.gemma4 import Gemma4Config

from halo.data.collators.span import MODEL_INPUTS, SpanCollator
from halo.data.span_rows import (
    DOCUMENT_HEADER,
    QUESTION_PREFIX,
    QUESTION_SUFFIX,
    SYSTEM_PROMPT,
    pack_records,
    tokenize_record,
)
from halo.models.span_loss import SpanLossWeights, span_objective
from halo.models.upstream.span_model import Gemma4ForSpanExtraction

VOCAB = 260


class CharTokenizer:
    """One token per character; offsets are exact."""

    bos_token_id = 1

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        out = {"input_ids": [min(ord(c), 255) + 4 for c in text]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out


def _record(doc, questions):
    return {"doc": doc, "questions": questions}


def _tiny_model():
    config = Gemma4Config(
        text_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 5,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "global_head_dim": 8,
            "vocab_size": VOCAB,
            "vocab_size_per_layer_input": VOCAB,
            "hidden_size_per_layer_input": 4,
            "max_position_embeddings": 4096,
            "pad_token_id": 0,
            "sliding_window": 16,
            "num_kv_shared_layers": 2,
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention",
            ],
        },
        vision_config=None,
        audio_config=None,
    )
    torch.manual_seed(0)
    return Gemma4ForSpanExtraction(config)


DOC = "The cup is red. The lamp is blue. The book is green."


def test_spans_map_to_the_right_tokens():
    record = _record(DOC, [{"text": "cup colour?", "spans": [[11, 14]], "answerable": True}])
    (group,) = tokenize_record(record, CharTokenizer(), 2000)
    start, end = group.spans[0][0]
    decoded = "".join(chr(t - 4) for t in group.prefix_ids[start : end + 1])
    assert decoded == DOC[11:14] == "red"
    assert group.doc_start == 1 + len(SYSTEM_PROMPT) + len(DOCUMENT_HEADER)


def test_questions_split_into_groups_when_a_row_cannot_hold_them_all():
    questions = [{"text": f"q{i}", "spans": [], "answerable": False} for i in range(6)]
    block = len(QUESTION_PREFIX) + 2 + len(QUESTION_SUFFIX)
    prefix = 1 + len(SYSTEM_PROMPT) + len(DOCUMENT_HEADER) + len(DOC)
    groups = tokenize_record(_record(DOC, questions), CharTokenizer(), prefix + 2 * block)
    assert [len(g.question_ids) for g in groups] == [2, 2, 2]
    assert all(g.length <= prefix + 2 * block for g in groups)


def test_a_document_longer_than_the_row_drops_its_questions():
    assert tokenize_record(_record(DOC, [{"text": "q", "spans": [], "answerable": False}]), CharTokenizer(), 50) == []


def test_packed_rows_train_end_to_end():
    records = [
        _record(
            DOC,
            [
                {"text": "cup?", "spans": [[11, 14]], "answerable": True},
                {"text": "pen?", "spans": [], "answerable": False},
            ],
        ),
        _record(DOC[:30], [{"text": "lamp?", "spans": [[27, 30]], "answerable": True}]),
    ]
    batch = {key: [r[key] for r in records] for key in ("doc", "questions")}
    max_length = 1000
    rows = pack_records(batch, CharTokenizer(), max_length)
    assert len(rows["input_ids"]) == 1 and len(rows["input_ids"][0]) <= max_length  # both groups share a row
    features = [{key: values[0] for key, values in rows.items()}]
    tensors = SpanCollator()(features)
    model = _tiny_model()
    outputs = model(**{k: tensors[k] for k in MODEL_INPUTS})
    loss, parts = span_objective(outputs, tensors, SpanLossWeights(), none_scale=1.0)
    loss.backward()
    assert parts["questions"] == 3
    heads_with_grad = [
        n for n, p in model.score_heads.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0
    ]
    assert heads_with_grad and torch.isfinite(loss)
    # The backbone gets gradient through the span heads.
    assert model.model.language_model.layers[0].self_attn.q_proj.weight.grad.abs().sum() > 0


def test_unmappable_and_inconsistent_spans_are_dropped_or_ignored():
    questions = [
        {"text": "a", "spans": [[200, 205]], "answerable": True},  # beyond the document: no token
        {"text": "b", "spans": [[11, 11]], "answerable": True},  # zero-length span
        {"text": "c", "spans": [[11, 14]], "answerable": False},  # spans on an unanswerable question
        {"text": "d", "spans": [[11, 14]], "answerable": True},
    ]
    (group,) = tokenize_record(_record(DOC, questions), CharTokenizer(), 2000)
    assert group.answerable == [False, True]  # a and b are dropped
    assert group.spans[0] == [] and len(group.spans[1]) == 1


def test_a_window_that_loses_everything_returns_empty_columns():
    batch = {"doc": [DOC], "questions": [[{"text": "q", "spans": [], "answerable": False}]]}
    out = pack_records(batch, CharTokenizer(), 50)
    assert out["input_ids"] == [] and set(out) == set(pack_records({**batch}, CharTokenizer(), 2000))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
