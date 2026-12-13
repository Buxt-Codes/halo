"""Pile-NER top-up: whole Pile-NER-type train documents, repaired against the test fingerprints and the repaired train,
are added until train reaches TARGET_QUESTIONS, each fingerprint-disjoint from the ones before. Writes
train_combined.jsonl, the shuffled repaired train plus the added documents."""

import glob
import json
import logging
import os
import random

import fingerprints as fp
import numpy as np
from leak_repair import run, tokenise_parts
from overlap_index import (
    build_table,
    doc_hit_intervals,
    load_test_question_keys,
    scan,
    templated_questions,
    test_hashes,
)
from records import POOLS, WORK, uniform_hash

logger = logging.getLogger(__name__)

N_CANDIDATES = 12000
TARGET_QUESTIONS = 760000


def _repair_candidates():
    cands = []
    with open(os.path.join(POOLS, "pile_ner", "pool.jsonl"), encoding="utf-8") as f:
        for line in f:
            if '"split": "train"' not in line:
                continue
            r = json.loads(line)
            if r["split"] != "train":
                continue
            r.pop("split")
            cands.append(r)
    cands.sort(key=lambda r: uniform_hash(r["id"] + "pile"))
    cands = cands[:N_CANDIDATES]
    cp = os.path.join(WORK, "pile_cand.jsonl")
    with open(cp, "w", encoding="utf-8") as f:
        for r in cands:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    logger.info("candidates %d", len(cands))
    build_table(cp, os.path.join(WORK, "pile_keys.npy"), os.path.join(WORK, "pile_masks.npy"))
    scanned = scan(
        os.path.join(WORK, "core_train.jsonl"),
        os.path.join(WORK, "scan_core_vs_pile.pkl"),
        os.path.join(WORK, "pile_keys.npy"),
        os.path.join(WORK, "pile_masks.npy"),
    )
    hcore = np.unique(scanned["h"])
    logger.info("pile hashes found in the repaired train: %d", len(hcore))
    bad = np.unique(np.concatenate([test_hashes(), hcore]))
    iv = doc_hit_intervals(cp, bad)
    logger.info("pile docs with any overlap %d of %d", len(iv), len(cands))
    ex, tx = load_test_question_keys()
    tk = {"exact": ex, "text": tx, "templ": templated_questions(os.path.join(WORK, "question_docs.pkl"))}
    bad_path = os.path.join(WORK, "pile_bad.npy")
    np.save(bad_path, bad)
    st = run(cp, os.path.join(WORK, "pile_parts"), iv, {}, tk, nchunk=28, bad_path=bad_path)
    logger.info("pile repair %s", dict(st))
    logger.info(
        "pile tokenise %s", dict(tokenise_parts(os.path.join(WORK, "pile_parts"), os.path.join(WORK, "pile_tok")))
    )


def add_pile_ner():
    _repair_candidates()
    with open(os.path.join(WORK, "core_train.jsonl"), encoding="utf-8") as f:
        core = list(f)
    rows = sum(len(json.loads(line)["questions"]) for line in core)
    logger.info("core rows %d docs %d", rows, len(core))
    pile = []
    for p in sorted(glob.glob(os.path.join(WORK, "pile_tok", "part*.jsonl"))):
        with open(p, encoding="utf-8") as f:
            pile += list(f)
    random.Random(3).shuffle(pile)
    add = []
    n = rows
    seen = set()
    skipped = 0
    for line in pile:
        if n >= TARGET_QUESTIONS:
            break
        r = json.loads(line)
        hh = set(fp.items(r["doc"])[0].tolist())
        if hh & seen:
            skipped += 1
            continue
        seen |= hh
        add.append(line)
        n += len(r["questions"])
    allr = core + add
    random.Random(11).shuffle(allr)
    with open(os.path.join(WORK, "train_combined.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(allr)
    logger.info(
        "pile docs skipped %d added %d rows %d total rows %d docs %d", skipped, len(add), n - rows, n, len(allr)
    )
