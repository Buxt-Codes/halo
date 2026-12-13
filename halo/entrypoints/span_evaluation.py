"""Scores a span extraction model on JSONL eval files: a seeded sample of records per file, packed to rows, decoded as
``SpanConfig`` decodes in training, and aggregated per file and across files."""

import json
import logging
import random
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from halo.configs.span import SpanConfig
from halo.data.collators.span import MODEL_INPUTS, SpanCollator
from halo.data.span_rows import pack_records
from halo.model_loading.checkpoint_coverage import from_pretrained_verified
from halo.model_loading.finalization import finalize_loaded_model
from halo.models.span_metrics import aggregate, batch_question_records
from halo.models.upstream.span_model import Gemma4ForSpanExtraction

logger = logging.getLogger(__name__)


def resolve_eval_files(location: str) -> list[Path]:
    """The JSONL files under a local directory, or under the dataset repo ``location`` names, sorted by path."""
    root = Path(location) if Path(location).is_dir() else Path(snapshot_download(location, repo_type="dataset"))
    files = sorted(root.rglob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"No .jsonl file under {root}.")
    return files


def load_span_model(path: str, seed: int, device: torch.device) -> Gemma4ForSpanExtraction:
    """The model at ``path`` in bf16. A checkpoint without heads (the release) gets heads drawn from ``seed``."""
    torch.manual_seed(seed)
    model = from_pretrained_verified(Gemma4ForSpanExtraction, path, dtype=torch.bfloat16).to(device).eval()
    finalize_loaded_model(model)
    return model


def sample_records(file: Path, seed: int, limit: int) -> list[dict]:
    with file.open() as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    return records if len(records) <= limit else random.Random(seed).sample(records, limit)


def pack_eval_rows(records: list[dict], tokenizer, max_length: int) -> list[dict[str, list]]:
    columns = pack_records(
        {"doc": [r["doc"] for r in records], "questions": [r["questions"] for r in records]}, tokenizer, max_length
    )
    return [{key: values[i] for key, values in columns.items()} for i in range(len(columns["input_ids"]))]


@torch.inference_mode()
def score_records(model, tokenizer, records: list[dict], max_length: int, device: torch.device) -> dict:
    """The aggregate metrics of ``records``. A question that fits no row of ``max_length`` tokens is left out of every
    metric but ``score``, which counts it as 0, so a model is not flattered by documents it was never run on."""
    questions = sum(len(record["questions"]) for record in records)
    scored = []
    for row in pack_eval_rows(records, tokenizer, max_length):
        batch = {key: value.to(device) for key, value in SpanCollator()([row]).items()}
        outputs = model(**{key: batch[key] for key in MODEL_INPUTS})
        scored += batch_question_records(outputs, batch, SpanConfig.peak_ratio)
    metrics = aggregate(scored, SpanConfig.answer_threshold) or {"questions": 0.0}
    metrics["score"] = metrics.get("score", 0.0) * metrics["questions"] / max(questions, 1)
    return {**metrics, "questions_total": float(questions)}


def evaluate_model(model_path: str, eval_data: str, seed: int, max_records_per_file: int, max_length: int) -> dict:
    """Per-file metrics and their macro average over every file of ``eval_data``; ``score`` is the headline, and
    ``coverage`` the share of questions that fit a row."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = load_span_model(model_path, seed, device)
    files = {}
    for file in resolve_eval_files(eval_data):
        records = sample_records(file, seed, max_records_per_file)
        files[file.stem] = score_records(model, tokenizer, records, max_length, device)
        logger.info(
            f"{file.stem}: score {files[file.stem]['score']:.4f} over {files[file.stem]['questions']:.0f} questions"
        )
    names = sorted({name for metrics in files.values() for name in metrics})
    macro = {name: float(np.nanmean([metrics.get(name, np.nan) for metrics in files.values()])) for name in names}
    coverage = sum(m["questions"] for m in files.values()) / max(sum(m["questions_total"] for m in files.values()), 1)
    return {
        "model": model_path,
        "seed": seed,
        "macro": macro,
        "score": macro["score"],
        "coverage": coverage,
        "files": files,
    }
