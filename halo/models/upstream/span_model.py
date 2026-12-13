"""Gemma 4 with span-extraction heads in place of the vocabulary projection.

The backbone is the composite checkpoint's text decoder, loaded under its own ``model.language_model`` keys, so the
base release's weights load unchanged; the vision and audio towers are not built. Rows come in the shared-document
layout of :mod:`halo.models.attention.span_attention`."""

import torch
import torch.nn as nn
from transformers import AutoModel
from transformers import initialization as init
from transformers.models.gemma4.configuration_gemma4 import Gemma4Config
from transformers.models.gemma4.modeling_gemma4 import Gemma4PreTrainedModel

from halo.models.attention.span_attention import SPAN_ATTENTION, SpanLayout, register_span_attention, span_masks
from halo.models.span_heads import LayerMix, ScaledLinear, ScoreHeads

# Fractions of the decoder's depth whose hidden states the heads mix; the last one is the final layer.
MIX_DEPTH_FRACTIONS = (0.5, 0.7, 0.85, 1.0)
HEAD_WIDTH = 256


def mixed_layer_indices(num_layers: int) -> list[int]:
    """Layer indices, 1-based as ``hidden_states`` counts them (0 is the embeddings), of the mixed states."""
    return sorted({max(1, round(fraction * num_layers)) for fraction in MIX_DEPTH_FRACTIONS})


class SpanBackbone(nn.Module):
    """Holds the text decoder at ``language_model``, the path the composite release stores it under, so its weights load
    from the base checkpoint without a rename."""

    def __init__(self, text_config):
        super().__init__()
        self.language_model = AutoModel.from_config(text_config)


class Gemma4ForSpanExtraction(Gemma4PreTrainedModel):
    config_class = Gemma4Config
    base_model_prefix = "model"
    _keys_to_ignore_on_load_unexpected = [r"^model\.(vision_tower|audio_tower|embed_vision|embed_audio)\."]

    def __init__(self, config: Gemma4Config):
        super().__init__(config)
        text_config = config.get_text_config()
        self.model = SpanBackbone(text_config)
        self.mixed_layers = mixed_layer_indices(text_config.num_hidden_layers)
        self.score_heads = ScoreHeads(text_config.hidden_size, HEAD_WIDTH, len(self.mixed_layers))
        self.model.language_model.config._attn_implementation = register_span_attention()
        self.post_init()

    def get_input_embeddings(self):
        return self.model.language_model.embed_tokens

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, ScaledLinear):
            init.uniform_(
                module.weight,
                -(module.weight.shape[1] ** -0.5) / module.scale,
                module.weight.shape[1] ** -0.5 / module.scale,
            )
            init.zeros_(module.bias)
        elif isinstance(module, LayerMix):
            init.zeros_(module.weights)
            init.ones_(module.gain)
        elif isinstance(module, ScoreHeads):
            init.normal_(module.biaffine, mean=0.0, std=0.02 / module.lr_scale)
            init.constant_(module.confidence_first, 1.0)
            init.zeros_(module.confidence_gaps)
            init.ones_(module.confidence_temperature)
            init.zeros_(module.attention_out.weight)
            init.zeros_(module.interaction_bias)
            init.zeros_(module.interaction_out.weight)

    def forward(
        self,
        input_ids: torch.LongTensor,
        position_ids: torch.LongTensor,
        group_ids: torch.LongTensor,
        segment_ids: torch.LongTensor,
        question_index: torch.LongTensor,
        question_doc_start: torch.LongTensor,
        question_doc_length: torch.LongTensor,
    ) -> dict[str, torch.Tensor]:
        """``question_index`` is ``[B, Q]``, ``-1`` on a padded question. ``question_doc_start`` and
        ``question_doc_length`` bound the contiguous document tokens a question's span may cover."""
        if self.model.language_model.config._attn_implementation != SPAN_ATTENTION:
            raise RuntimeError(
                f"The backbone runs attention {self.model.language_model.config._attn_implementation!r}; span extraction rows need "
                f"{SPAN_ATTENTION!r}, the only implementation that reads their shared-document layout."
            )
        layout = SpanLayout(group_ids, segment_ids, position_ids)
        outputs = self.model.language_model(
            input_ids=input_ids,
            attention_mask=span_masks(layout),
            position_ids=position_ids,
            use_cache=False,
            output_hidden_states=True,
        )
        states = [outputs.hidden_states[i] for i in self.mixed_layers[:-1]] + [outputs.last_hidden_state]
        return self.score_heads(
            states,
            question_index,
            question_doc_start,
            question_doc_length,
            group_ids,
            segment_ids,
            [[(span.start, span.prefix_end) for span in row] for row in layout.group_spans()],
        )
