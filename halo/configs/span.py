from dataclasses import dataclass, field
from typing import ClassVar

from transformers import TrainingArguments

from halo.config_validation import ValidatedConfig, require_finite, require_int
from halo.configs.script_arguments import CommonScriptArguments, DatasetNumProcArguments
from halo.models.span_loss import SpanLossWeights


@dataclass
class SpanScriptArguments(CommonScriptArguments):
    PROJECT_NAME: ClassVar[str] = "span"


@dataclass
class SpanConfig(DatasetNumProcArguments, ValidatedConfig, TrainingArguments):
    max_length: int = field(
        default=32768,
        metadata={
            "help": "Tokens per packed row. Records are packed into rows of at most this length, so every micro-batch "
            "holds about the same token count. A document whose prefix and shortest question exceed it is dropped."
        },
    )
    disable_dropout: bool = field(default=True, metadata={"help": "Whether to disable dropout in the model."})
    remove_unused_columns: bool = field(
        default=False,
        metadata={"help": "Keep the dataset's layout columns: the model's forward takes them by name."},
    )
    positive_weight: float = field(
        default=SpanLossWeights.positive_weight, metadata={"help": "pos_weight of the inside and begin BCE."}
    )
    unanswerable_weight: float = field(
        default=SpanLossWeights.unanswerable_weight,
        metadata={"help": "Weight of an unanswerable question's per-token loss against an answerable one's."},
    )
    begin_weight: float = field(
        default=SpanLossWeights.begin_weight, metadata={"help": "Weight of the begin channel against inside."}
    )
    none_weight: float = field(
        default=SpanLossWeights.none_weight,
        metadata={"help": "Weight of the zero-span term on an unanswerable question's largest inside logit."},
    )
    none_margin: float = field(default=SpanLossWeights.none_margin, metadata={"help": "Margin of the zero-span term."})
    peak_weight: float = field(
        default=SpanLossWeights.peak_weight,
        metadata={"help": "Weight of the listwise term lifting gold inside logits over the hardest non-gold ones."},
    )
    fire_weight: float = field(
        default=SpanLossWeights.fire_weight,
        metadata={"help": "Weight of the term pushing the best gold inside logit over fire_margin."},
    )
    fire_margin: float = field(default=SpanLossWeights.fire_margin, metadata={"help": "Margin of the must-fire term."})
    none_start_fraction: float = field(
        default=0.3,
        metadata={
            "help": "Fraction of training before the zero-span term starts; from step one it collapses the head."
        },
    )
    none_ramp_fraction: float = field(
        default=0.2, metadata={"help": "Fraction of training over which the zero-span term ramps to full weight."}
    )
    abstain_weight: float = field(
        default=SpanLossWeights.abstain_weight, metadata={"help": "Weight of the answerable-logit loss."}
    )
    confidence_weight: float = field(
        default=SpanLossWeights.confidence_weight, metadata={"help": "Weight of the ordinal confidence loss."}
    )
    norm_tokens: int = field(
        default=SpanLossWeights.norm_tokens,
        metadata={"help": "Document length past which a question's negative tokens are scaled down to this count."},
    )
    boundary_tokens: int = field(
        default=SpanLossWeights.boundary_tokens,
        metadata={"help": "Negative tokens within this distance of gold keep full weight when negatives are scaled."},
    )
    answer_threshold: float = field(
        default=0.5, metadata={"help": "Answerable probability under which a question counts as predicting nothing."}
    )
    peak_ratio: float = field(
        default=0.7,
        metadata={"help": "Decode each question at this share of its strongest inside probability, never under 0.05."},
    )

    def _validate_fields(self) -> None:
        super()._validate_fields()
        owner = type(self).__name__
        require_int(owner, gt=0, max_length=self.max_length, norm_tokens=self.norm_tokens)
        require_int(owner, ge=0, boundary_tokens=self.boundary_tokens)
        require_finite(
            owner,
            ge=0,
            positive_weight=self.positive_weight,
            unanswerable_weight=self.unanswerable_weight,
            begin_weight=self.begin_weight,
            none_weight=self.none_weight,
            none_margin=self.none_margin,
            peak_weight=self.peak_weight,
            fire_weight=self.fire_weight,
            fire_margin=self.fire_margin,
            abstain_weight=self.abstain_weight,
            confidence_weight=self.confidence_weight,
        )
        require_finite(owner, ge=0, lt=1, none_start_fraction=self.none_start_fraction)
        require_finite(owner, gt=0, lt=1, none_ramp_fraction=self.none_ramp_fraction)
        require_finite(owner, gt=0, lt=1, answer_threshold=self.answer_threshold, peak_ratio=self.peak_ratio)
        if self.none_start_fraction + self.none_ramp_fraction > 1:
            raise ValueError(
                "none_start_fraction + none_ramp_fraction exceeds 1: the zero-span term would never reach full weight."
            )
