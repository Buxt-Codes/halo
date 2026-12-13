"""Builds GemmaSpan-data. Run the stages in order from any directory; each writes under work/ beside this file and the
last ones write dataset/{train,dev,cal}.jsonl and dataset/test/*.jsonl. ContractNLI is read from
work/raw/contract_nli/contract-nli.zip (the release at stanfordnlp.github.io/contract-nli); everything else downloads.

    python build.py pools [source ...] [--force]  per-source pools
    python build.py filler                        haystack filler passages
    python build.py assemble                      decontaminated train/dev/cal/test with haystacks and negatives
    python build.py test-haystacks                held-out haystack test files
    python build.py validate                      quality gates over the assembled split
    python build.py index                         held-out fingerprint index, question frequency, train scan
    python build.py haystack-dedupe               duplicate haystack filler
    python build.py repair                        leak repair of the assembled train
    python build.py pile-ner                      Pile-NER top-up of train
    python build.py dev-cal                       final dev and cal
    python build.py finalize                      final test files and the exact-document safety net
    python build.py test-overlap                  recompute the test-overlap list (the shipped list is used)
    python build.py resample                      final train
    python build.py all                           every stage above in order
"""

import logging
import os
import sys

from assemble import assemble
from dev_cal import build_dev_cal
from filler import build_filler
from final_splits import write_final_splits
from haystack_dedupe import dedupe_haystack_filler
from haystacks import build_test_haystacks
from leak_repair import repair_train
from overlap_index import build_heldout_index, count_question_docs, scan
from pile_ner_topup import add_pile_ner
from pools import build_pools
from records import ASSEMBLED, WORK
from resample_train import resample_train
from test_overlap import flag_test_overlap
from validate import validate


def build_index():
    build_heldout_index()
    train = os.path.join(ASSEMBLED, "train.jsonl")
    count_question_docs(train, os.path.join(WORK, "question_docs.pkl"))
    scan(train, os.path.join(WORK, "scan_train.pkl"))


STAGES = {
    "pools": build_pools,
    "filler": build_filler,
    "assemble": assemble,
    "test-haystacks": build_test_haystacks,
    "validate": validate,
    "index": build_index,
    "haystack-dedupe": dedupe_haystack_filler,
    "repair": repair_train,
    "pile-ner": add_pile_ner,
    "dev-cal": build_dev_cal,
    "finalize": write_final_splits,
    "test-overlap": flag_test_overlap,
    "resample": resample_train,
}


def main(argv):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    stage, args = argv[0], argv[1:]
    if stage == "pools":
        build_pools([a for a in args if a != "--force"] or None, force="--force" in args)
    elif stage == "all":
        for fn in STAGES.values():
            fn()
    elif stage in STAGES:
        STAGES[stage]()
    else:
        raise SystemExit(f"unknown stage {stage!r}; stages: {', '.join(STAGES)}, all")


if __name__ == "__main__":
    main(sys.argv[1:])
