"""Score a span extraction model on JSONL eval files and print its headline ``score``: the mean over files of the gated
token F1 over every question, 0 for one too long to fit a row. ``--model`` is a checkpoint directory or hub id, so one
command scores the release base model (heads drawn from ``--seed``) and a trained one."""

import argparse
import json
from pathlib import Path

from halo.entrypoints.span_evaluation import evaluate_model
from halo.log import configure_cli_logging


def parse_args():
    parser = argparse.ArgumentParser(description="Score a span extraction model")
    parser.add_argument("--model", required=True, help="Checkpoint directory or hub id; heads load when it has them")
    parser.add_argument("--eval_data", required=True, help="Directory of .jsonl files, or a hub dataset repo id")
    parser.add_argument("--seed", type=int, default=0, help="Draws each file's sample and a headless model's heads")
    parser.add_argument(
        "--max_records_per_file", type=int, default=100, help="Records sampled from each file, all of a smaller file"
    )
    parser.add_argument("--max_length", type=int, default=131072, help="Tokens per packed row")
    parser.add_argument("--output", type=Path, help="Where to write the per-file metrics as JSON")
    return parser.parse_args()


def main():
    configure_cli_logging()
    args = parse_args()
    result = evaluate_model(args.model, args.eval_data, args.seed, args.max_records_per_file, args.max_length)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2))
    print(f"score={result['score']:.4f} seed={args.seed} coverage={result['coverage']:.4f} model={args.model}")


if __name__ == "__main__":
    main()
