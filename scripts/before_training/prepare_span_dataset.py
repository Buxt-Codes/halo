#!/usr/bin/env python
"""Write span extraction JSONL files as the ``DatasetDict`` directory ``scripts/training/span.py`` loads: ``train`` from
``--train``, and ``test`` (the split training evaluates on) from ``--dev``."""

import argparse

from datasets import DatasetDict, load_dataset

from halo.log import configure_cli_logging


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare a span extraction dataset directory")
    parser.add_argument("--train", required=True, help="JSONL of training records {doc, questions}")
    parser.add_argument("--dev", required=True, help="JSONL of held-out records, evaluated during training")
    parser.add_argument("--output_dir", required=True, help="Directory to write; set it as `dataset` in the config")
    return parser.parse_args()


def main():
    configure_cli_logging()
    args = parse_args()
    splits = {"train": args.train, "test": args.dev}
    DatasetDict(
        {name: load_dataset("json", data_files=path, split="train") for name, path in splits.items()}
    ).save_to_disk(args.output_dir)


if __name__ == "__main__":
    main()
