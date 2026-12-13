"""Final train: work/train_before_resample.jsonl without the test-overlap documents, each source repeated or thinned by
its factor, shuffled globally into dataset/train.jsonl.

The span rows pack consecutive windows of 256 records and the trainer has no source weights, so a repeat or a cap has
to exist as records of the file. The global shuffle spreads the copies of a document over different windows, and a
copy's questions are reshuffled so that it is not a byte-identical record."""

import hashlib
import json
import logging
import os
import random

from records import DATASET, ROOT, WORK

logger = logging.getLogger(__name__)

# >= 1: floor(m) copies plus one more with probability m - floor(m); < 1: keep each document with probability m.
# Small sources follow m = clip(sqrt(40000 / questions), 1, 3). The packer pads the last row of every 256-record
# window, so these factors also keep the packed row count close to that of the unresampled file.
FACTORS = {
    "haystack": 0.8,
    "mrqa_searchqa": 0.8,
    "musique": 1.0,
    "mrqa_triviaqa": 1.0,
    "mrqa_nq": 1.25,
    "mrqa_hotpot": 1.25,
    "mrqa_newsqa": 1.5,
    "duorc": 1.5,
    "squad2": 1.25,
    "ontonotes_ner": 1.0,
    "pile_ner": 1.0,
    "quoref": 1.6,
    "drop": 1.6,
    "cuad": 1.6,
    "multispanqa": 1.7,
    "conll_ner": 2.0,
    "contract_nli": 2.0,
    "qasper": 2.0,
    "covid_qa": 3.0,
    "clapnq": 3.0,
    "tydi_goldp": 3.0,
    "subjqa": 3.0,
    "ropes": 3.0,
    "adversarial_qa": 3.0,
}
EXCLUDE_LIST = os.path.join(ROOT, "test_overlap_doc_md5.txt")
SEED = 0


def _copies(factor, rng):
    whole = int(factor)
    return whole + (rng.random() < factor - whole)


def resample_train():
    train = os.path.join(WORK, "train_before_resample.jsonl")
    with open(EXCLUDE_LIST) as f:
        excluded = set(f.read().split())
    rng = random.Random(SEED)
    plan = []  # (offset, length, copy index)
    dropped = 0
    offset = 0
    with open(train, "rb") as handle:
        for line in handle:
            record = json.loads(line)
            if hashlib.md5(record["doc"].encode()).hexdigest() in excluded:
                dropped += 1
            else:
                for copy in range(_copies(FACTORS[record["src"]], rng)):
                    plan.append((offset, len(line), copy))
            offset += len(line)
    rng.shuffle(plan)
    logger.info("excluded %d test-overlap train documents; %d records out", dropped, len(plan))
    os.makedirs(DATASET, exist_ok=True)
    with open(train, "rb") as source, open(os.path.join(DATASET, "train.jsonl"), "wb") as sink:
        for position, length, copy in plan:
            source.seek(position)
            line = source.read(length)
            if copy:
                record = json.loads(line)
                random.Random(f"{record['id']}:{copy}:{SEED}").shuffle(record["questions"])
                line = (json.dumps(record, ensure_ascii=False) + "\n").encode()
            sink.write(line)
