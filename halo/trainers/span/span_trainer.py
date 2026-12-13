"""Span extraction trainer: FSDP2 data parallelism over packed rows, the span objective with its delayed zero-span term,
and an evaluation that decodes spans and reports token and span F1, zero-span correctness and abstain calibration."""

from typing import Any

import torch
import torch.nn as nn
from datasets import Dataset
from transformers import PreTrainedModel, PreTrainedTokenizerBase, Trainer
from transformers.trainer_callback import TrainerCallback

from halo.configs.span import SpanConfig
from halo.data.collators.span import MODEL_INPUTS, SpanCollator
from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.dtype import resolve_training_dtype
from halo.model_loading.parallel.peft_setup import prepare_policy_model
from halo.models.attention.span_attention import warm_span_kernels
from halo.models.span_loss import SpanLossWeights, span_objective
from halo.models.span_metrics import aggregate, batch_question_records
from halo.runtime.collectives import barrier, combine_across_ranks
from halo.trainers.distributed_trainer import DistributedTrainerMixin


class SpanTrainer(DistributedTrainerMixin, Trainer):
    """Rows are packed to ``max_length`` tokens, so a micro-batch's size does not depend on any one document."""

    _tag_names = ["span"]

    PP_REFUSAL = "the heads mix hidden states of several layers and read every question's document window"
    LOSS_IS_OWN_MEAN = True

    def __init__(
        self,
        model: PreTrainedModel | nn.Module,
        args: SpanConfig,
        train_dataset: Dataset | None = None,
        eval_dataset: Dataset | dict[str, Dataset] | None = None,
        processing_class: PreTrainedTokenizerBase | None = None,
        callbacks: list[TrainerCallback] | None = None,
        optimizers: tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR] = (None, None),
        parallelism_config: ParallelismConfig = None,
        save_sharded_ep: bool = False,
        dataset_presharded: bool = False,
        **kwargs,
    ):
        dist_kwargs = self._init_distributed_config(
            kwargs,
            training_args=args,
            parallelism_config=parallelism_config,
            save_sharded_ep=save_sharded_ep,
            dataset_presharded=dataset_presharded,
            model=model,
            peft_config=None,
        )
        model = dist_kwargs.pop("model")
        dist_kwargs.pop("peft_config")
        model, _ = prepare_policy_model(model, None, args, disable_dropout=args.disable_dropout, merge_existing=False)
        self._loss_weights = SpanLossWeights.from_args(args)
        self._part_sums: dict[str, torch.Tensor] = {}
        self._part_count = 0
        self._eval_records: list[dict[str, float]] = []
        super().__init__(
            model=model,
            args=args,
            data_collator=SpanCollator(),
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
            **dist_kwargs,
        )
        self.model.add_model_tags(self._tag_names)
        self._configure_distributed_modes()

    def train(self, *args, **kwargs):
        """COLLECTIVE. Compiles every FlexAttention graph first, on every rank, so none compiles inside a step."""
        if torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
            warm_span_kernels(self.model, dtype=resolve_training_dtype(self.args), device=device)
        barrier()
        return super().train(*args, **kwargs)

    def zero_span_scale(self) -> float:
        """How much of the zero-span term applies: 0 until ``none_start_fraction`` of training, then a linear ramp to 1;
        1 at evaluation."""
        if not self.model.training:
            return 1.0
        progress = self.state.global_step / max(self.state.max_steps, 1)
        return min(1.0, max(0.0, (progress - self.args.none_start_fraction) / self.args.none_ramp_fraction))

    def compute_loss(
        self,
        model: PreTrainedModel | nn.Module,
        inputs: dict[str, torch.Tensor | Any],
        return_outputs=False,
        num_items_in_batch=None,
    ):
        outputs = model(**{key: inputs[key] for key in MODEL_INPUTS})
        loss, parts = span_objective(outputs, inputs, self._loss_weights, self.zero_span_scale())
        if model.training:
            for name, value in parts.items():
                self._part_sums[name] = self._part_sums.get(name, 0) + value
            self._part_count += 1
        return (loss, outputs) if return_outputs else loss

    def log(self, logs: dict[str, float], start_time: float | None = None):
        """The mean of each loss part over the micro-batches since the last log; read back once per log."""
        if self._part_count:
            logs.update({name: (total / self._part_count).item() for name, total in self._part_sums.items()})
            logs["zero_span_scale"] = self.zero_span_scale()
            self._part_sums, self._part_count = {}, 0
        super().log(logs, start_time)

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            outputs = model(**{key: inputs[key] for key in MODEL_INPUTS})
            loss, _ = span_objective(outputs, inputs, self._loss_weights, 1.0)
        self._eval_records += batch_question_records(
            outputs, inputs, self.args.peak_ratio, self.eval_split_rows(inputs["input_ids"].shape[0])
        )
        return loss.detach(), None, None

    def evaluate(self, *args, **kwargs):
        """COLLECTIVE. The loop's loss, then the span metrics over every rank's questions, logged under the same prefix."""
        self._eval_records = []
        metrics = super().evaluate(*args, **kwargs)
        prefix = kwargs.get("metric_key_prefix", "eval")
        answer_threshold = self.args.answer_threshold
        combined = combine_across_ranks(
            self._eval_records,
            lambda parts: aggregate([record for part in parts for record in part], answer_threshold),
            what="span evaluation records",
        )
        self._eval_records = []
        span_metrics = {f"{prefix}_{name}": value for name, value in combined.items()}
        self.log(span_metrics)
        metrics.update(span_metrics)
        return metrics
