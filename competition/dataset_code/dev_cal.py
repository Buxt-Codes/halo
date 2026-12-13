"""Dev and cal splits, disjoint from the final train, from every test file and from each other: the candidate documents
(assembled dev and cal, the candidate dev pool, a Pile-NER dev slice) are repaired against train and test, cal is drawn
stratified by source, and dev is repaired against cal. Writes dataset/dev.jsonl and dataset/cal.jsonl."""

import collections
import glob
import json
import logging
import os
import random
import shutil
from concurrent.futures import ProcessPoolExecutor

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
from records import ASSEMBLED, DATASET, POOLS, WORK, byte_ranges, concat_parts, jl_iter, read_lines_range, uniform_hash

logger = logging.getLogger(__name__)

N_PILE_DEV = 70
N_CAL = 400


def _keys_chunk(a):
    p, s, e = a
    ex = set()
    tx = set()
    groups = set()
    for _, r in read_lines_range(p, s, e):
        groups.add(r["group"])
        for q in r["questions"]:
            qn = fp.norm_str(q["text"])
            ex.add((qn, "|".join(sorted(fp.norm_str(r["doc"][a_:b_]) for a_, b_ in q["spans"]))))
            tx.add(qn)
    return ex, tx, groups


def file_keys(path):
    """Returns (exact (question, answers) keys, question texts, groups) of a JSONL file."""
    ex = set()
    tx = set()
    gr = set()
    with ProcessPoolExecutor(14) as pool:
        for a, b, c in pool.map(_keys_chunk, [(path, s, e) for s, e in byte_ranges(path, 56)]):
            ex |= a
            tx |= b
            gr |= c
    return ex, tx, gr


def _repair_against(inp, bad, tk, outname):
    """Leak repair of ``inp`` against the sorted hashes ``bad`` and question keys ``tk``; returns the repaired file."""
    bp = os.path.join(WORK, outname + "_bad.npy")
    np.save(bp, bad)
    iv = doc_hit_intervals(inp, bad)
    parts = os.path.join(WORK, outname + "_parts")
    st = run(inp, parts, iv, {}, tk, nchunk=14, bad_path=bp)
    st2 = tokenise_parts(parts, os.path.join(WORK, outname + "_tok"))
    logger.info("%s docs with overlap %d repair %s tokenise %s", outname, len(iv), dict(st), dict(st2))
    out = os.path.join(WORK, outname + ".jsonl")
    concat_parts(os.path.join(WORK, outname + "_tok"), out)
    return out


def _write(path, recs):
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def build_dev_cal():
    train = os.path.join(WORK, "train_combined.jsonl")
    pd_ = []
    with open(os.path.join(POOLS, "pile_ner", "pool.jsonl"), encoding="utf-8") as f:
        for line in f:
            if '"split": "dev"' not in line:
                continue
            r = json.loads(line)
            if r["split"] == "dev":
                pd_.append(r)
    pd_.sort(key=lambda r: uniform_hash(r["id"] + "pdev"))
    pile_dev = os.path.join(WORK, "pile_dev.jsonl")
    _write(pile_dev, pd_[:N_PILE_DEV])
    rs = []
    seen_h = set()
    seen_id = set()
    skipped = collections.Counter()
    for nm, p in (
        ("dev", os.path.join(ASSEMBLED, "dev.jsonl")),
        ("cal", os.path.join(ASSEMBLED, "cal.jsonl")),
        ("cand", os.path.join(WORK, "cand_dev.jsonl")),
        ("pile_dev", pile_dev),
    ):
        for r in jl_iter(p):
            r.pop("split", None)
            r.pop("needles", None)
            h = fp.norm_str(r["doc"])
            if h in seen_h or r["id"] in seen_id:
                skipped["duplicate_doc_in_candidates"] += 1
                continue
            seen_h.add(h)
            seen_id.add(r["id"])
            rs.append(r)
            skipped["cand_" + nm] += 1
    allp = os.path.join(WORK, "dev_candidates.jsonl")
    _write(allp, rs)
    logger.info("candidate dev docs %d %s", len(rs), dict(skipped))
    build_table(allp, os.path.join(WORK, "dev_keys.npy"), os.path.join(WORK, "dev_masks.npy"))
    scanned = scan(
        train,
        os.path.join(WORK, "scan_train_vs_dev.pkl"),
        os.path.join(WORK, "dev_keys.npy"),
        os.path.join(WORK, "dev_masks.npy"),
    )
    htrain = np.unique(scanned["h"])
    logger.info("dev-candidate hashes present in train: %d", len(htrain))
    tex, ttx, tgr = file_keys(train)
    templ = templated_questions(os.path.join(WORK, "question_docs.pkl"))
    ex_t, tx_t = load_test_question_keys()
    ex = set(tex) | ex_t
    tx = set(ttx) | tx_t
    tgroups = set()
    for p_ in glob.glob(os.path.join(ASSEMBLED, "test", "*.jsonl")):
        tgroups |= {r_["group"] for r_ in jl_iter(p_) if not r_["group"].startswith("hay:")}
    keepg = [r for r in rs if (r["group"] not in tgr and r["group"] not in tgroups) or r["group"].startswith("hay:")]
    logger.info("dropped for a group in train or test: %d", len(rs) - len(keepg))
    rs = keepg
    _write(allp, rs)
    d1 = _repair_against(
        allp,
        np.unique(np.concatenate([test_hashes(), htrain])),
        {"exact": ex, "text": tx, "templ": templ},
        "dev_vs_train",
    )
    recs = list(jl_iter(d1))
    random.Random(7).shuffle(recs)
    by = collections.defaultdict(list)
    for r in recs:
        by[r["src"]].append(r)
    cal = []
    quota = {s: max(1, round(N_CAL * len(v) / len(recs))) for s, v in by.items()}
    for s, v in by.items():
        cal += v[: min(quota[s], len(v), max(1, int(0.15 * N_CAL)))]
    cal_ids = {r["id"] for r in cal}
    dev = [r for r in recs if r["id"] not in cal_ids]
    if len(cal) < N_CAL:
        extra = dev[: N_CAL - len(cal)]
        cal += extra
        dev = dev[len(extra) :]
    cp = os.path.join(WORK, "cal_pre.jsonl")
    dp = os.path.join(WORK, "dev_pre.jsonl")
    _write(cp, cal)
    cal_h = np.unique(np.concatenate([fp.items(r["doc"])[0] for r in cal]))
    cex, ctx, cgr = file_keys(cp)
    dev = [r for r in dev if not (r["group"] in cgr and not r["group"].startswith("hay:"))]
    _write(dp, dev)
    d2 = _repair_against(dp, cal_h, {"exact": cex, "text": ctx, "templ": templ}, "dev_vs_cal")
    os.makedirs(DATASET, exist_ok=True)
    shutil.copyfile(cp, os.path.join(DATASET, "cal.jsonl"))
    shutil.copyfile(d2, os.path.join(DATASET, "dev.jsonl"))
    logger.info("dev docs %d cal docs %d", sum(1 for _ in jl_iter(d2)), len(cal))
