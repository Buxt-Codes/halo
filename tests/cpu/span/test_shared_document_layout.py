#!/usr/bin/env python
"""Shared-document rows: a question packed beside siblings and other documents scores exactly what it scores in a row
of its own."""

import pytest
import torch
from transformers.models.gemma4 import Gemma4Config

from halo.models.attention.span_attention import PAD_GROUP, SpanLayout
from halo.models.upstream.span_model import Gemma4ForSpanExtraction

VOCAB = 128


def _tiny_config() -> Gemma4Config:
    return Gemma4Config(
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
            "max_position_embeddings": 512,
            "pad_token_id": 0,
            "sliding_window": 6,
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


def _group(generator, prefix_len, question_lens, group_id):
    """Tokens, positions, segments of one group: a prefix then question blocks."""
    ids = [torch.randint(1, VOCAB, (prefix_len,), generator=generator)]
    seg = [torch.zeros(prefix_len, dtype=torch.long)]
    pos = [torch.arange(prefix_len)]
    readouts = []
    cursor = prefix_len
    for k, n in enumerate(question_lens, start=1):
        ids.append(torch.randint(1, VOCAB, (n,), generator=generator))
        seg.append(torch.full((n,), k, dtype=torch.long))
        pos.append(prefix_len + torch.arange(n))
        readouts.append(cursor + n - 1)
        cursor += n
    return torch.cat(ids), torch.cat(pos), torch.cat(seg), readouts, torch.full((cursor,), group_id)


def _pack(groups, pad_to):
    ids, pos, seg, grp, q_index, q_start, q_length = [], [], [], [], [], [], []
    offset = 0
    for i, p, s, readouts, gid in groups:
        ids.append(i), pos.append(p), seg.append(s), grp.append(gid)
        prefix = int((s == 0).sum())
        q_index += [offset + r for r in readouts]
        q_start += [offset] * len(readouts)
        q_length += [prefix] * len(readouts)
        offset += len(i)
    pad = pad_to - offset

    def cat(xs, fill):
        return torch.cat([*xs, torch.full((pad,), fill, dtype=xs[0].dtype)])

    return {
        "input_ids": cat(ids, 0)[None],
        "position_ids": cat(pos, 0)[None],
        "group_ids": cat(grp, PAD_GROUP)[None],
        "segment_ids": cat(seg, 0)[None],
        "question_index": torch.tensor(q_index)[None],
        "question_doc_start": torch.tensor(q_start)[None],
        "question_doc_length": torch.tensor(q_length)[None],
    }


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return Gemma4ForSpanExtraction(_tiny_config()).eval()


def _outputs(model, batch):
    with torch.no_grad():
        return model(**batch)


def test_packed_questions_match_single_question_rows(model):
    generator = torch.Generator().manual_seed(1)
    # Prefix 11 is longer than the window of 6, so the sliding layers truncate and the global layer does not.
    a = _group(generator, 11, [3, 4, 2], 0)
    b = _group(generator, 9, [5], 1)
    packed = _outputs(model, _pack([a, b], pad_to=48))
    q_cursor = 0
    for group, n_questions in ((a, 3), (b, 1)):
        for k in range(n_questions):
            ids, pos, seg, readouts, gid = group
            keep = (seg == 0) | (seg == k + 1)
            solo_group = (
                ids[keep],
                pos[keep],
                seg[keep],
                [int(keep[: readouts[k] + 1].sum()) - 1],
                torch.zeros_like(gid[keep]),
            )
            alone = _outputs(model, _pack([solo_group], pad_to=int(keep.sum())))
            solo_doc = int((seg == 0).sum())
            row = packed["inside"][0, q_cursor]
            torch.testing.assert_close(row[:solo_doc], alone["inside"][0, 0, :solo_doc], atol=2e-5, rtol=1e-4)
            torch.testing.assert_close(
                packed["answerable"][0, q_cursor], alone["answerable"][0, 0], atol=2e-5, rtol=1e-4
            )
            q_cursor += 1


def test_questions_never_see_siblings_or_other_groups(model):
    generator = torch.Generator().manual_seed(2)
    a = _group(generator, 10, [3, 3], 0)
    b = _group(generator, 8, [4], 1)
    batch = _pack([a, b], pad_to=40)
    base = _outputs(model, batch)
    perturbed = {k: v.clone() for k, v in batch.items()}
    # Replace group b's tokens and group a's second question: group a's first question must not move.
    first_q_end = 10 + 3
    perturbed["input_ids"][0, first_q_end:] = torch.randint(1, VOCAB, (40 - first_q_end,), generator=generator)
    moved = _outputs(model, perturbed)
    torch.testing.assert_close(base["answerable"][0, 0], moved["answerable"][0, 0], atol=2e-5, rtol=1e-4)
    assert not torch.allclose(base["answerable"][0, 1], moved["answerable"][0, 1])


def test_dense_mask_rule_is_a_partial_order_per_group():
    group = torch.tensor([0, 0, 0, 0, 0, 1, 1, PAD_GROUP])
    seg = torch.tensor([0, 0, 1, 2, 2, 0, 1, 0])
    pos = torch.tensor([0, 1, 2, 2, 3, 0, 1, 0])
    mask = SpanLayout(group[None], seg[None], pos[None]).dense_mask(None)[0, 0]
    assert mask[3, 1] and mask[3, 3] and not mask[3, 2]  # a second-block token sees prefix and itself, not block one
    assert mask[4, 3] and not mask[4, 2]
    assert not mask[5:7, :5].any()  # another group is invisible
    assert mask[7, 7] and mask[7].sum() == 1  # padding sees itself only


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
