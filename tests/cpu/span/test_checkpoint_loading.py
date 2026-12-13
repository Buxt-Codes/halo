#!/usr/bin/env python
"""The span model loads from a base composite release: backbone weights equal, head weights initialised."""

import pytest
import torch
from transformers.models.gemma4 import Gemma4Config, Gemma4ForConditionalGeneration

from halo.model_loading.checkpoint_coverage import from_pretrained_verified
from halo.models.upstream.span_model import Gemma4ForSpanExtraction

VOCAB = 128


@pytest.fixture(scope="module")
def release(tmp_path_factory):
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
    )
    torch.manual_seed(0)
    base = Gemma4ForConditionalGeneration(config)
    path = tmp_path_factory.mktemp("release")
    base.save_pretrained(path)
    return base, path


def test_backbone_weights_load_and_only_heads_are_missing(release):
    base, path = release
    # The coverage gate raises on any missing key outside the task heads, so loading at all proves the backbone is whole.
    model = from_pretrained_verified(Gemma4ForSpanExtraction, path)
    source = base.model.language_model.state_dict()
    for name, tensor in model.model.language_model.state_dict().items():
        torch.testing.assert_close(tensor, source[name], msg=name)


def test_head_weights_are_initialised_not_uninitialised_memory(release):
    _, path = release
    model = from_pretrained_verified(Gemma4ForSpanExtraction, path)
    heads = model.score_heads
    assert heads.biaffine.std() < 0.01 and heads.biaffine.abs().max() < 0.1
    assert heads.confidence_first.item() == 1.0 and heads.confidence_gaps.abs().sum() == 0
    assert heads.confidence_temperature.item() == 1.0
    assert heads.mix.weights.abs().sum() == 0 and heads.mix.gain.item() == 1.0
    # The interaction paths start silent, so fresh heads score as the biaffine match alone.
    assert heads.attention_out.weight.abs().sum() == 0 and heads.interaction_out.weight.abs().sum() == 0
    assert heads.interaction_bias.abs().sum() == 0
    for module in heads.modules():
        if hasattr(module, "scale") and hasattr(module, "weight"):
            assert module.weight.abs().max() <= module.weight.shape[1] ** -0.5 / module.scale + 1e-9
            assert module.bias.abs().sum() == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
