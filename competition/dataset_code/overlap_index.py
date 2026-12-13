"""Fingerprint index of the held-out documents and the scans against it. ``build_heldout_index`` writes keys.npy and
masks.npy (one bit per held-out file: every test file, then dev, cal and the candidate dev pool) and heldq.pkl (their
normalised question keys); ``count_question_docs`` counts in how many train documents each question text appears; ``scan``
lists the fingerprint hits of a JSONL file against a table."""

import collections
import glob
import json
import logging
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import fingerprints as fp
import numpy as np
from records import ASSEMBLED, POOLS, WORK, byte_ranges, jl_iter, read_lines_range

logger = logging.getLogger(__name__)

TEST_BITS = (1 << 31) - 1  # mask bits of the test files, which come first in the table


def _question_texts(a):
    p, s, e = a
    c = collections.Counter()
    for _, r in read_lines_range(p, s, e):
        for t in {fp.norm_str(q["text"]) for q in r["questions"]}:
            c[t] += 1
    return c


def count_question_docs(path, out):
    """Pickles a Counter: normalised question text -> number of documents of ``path`` that ask it."""
    c = collections.Counter()
    with ProcessPoolExecutor(14) as ex:
        for x in ex.map(_question_texts, [(path, s, e) for s, e in byte_ranges(path, 140)]):
            c.update(x)
    with open(out, "wb") as f:
        pickle.dump(c, f)
    return c


def templated_questions(question_docs_path):
    """Question texts asked of at least five train documents; the question-level leak rules exempt them."""
    with open(question_docs_path, "rb") as f:
        qd = pickle.load(f)
    return {k for k, v in qd.items() if v >= 5}


def load_test_question_keys():
    """Returns (exact (question, answers) keys, question texts) of every test file of heldq.pkl."""
    with open(os.path.join(WORK, "heldq.pkl"), "rb") as f:
        hq = pickle.load(f)
    ex = set()
    tx = set()
    for name, v in hq["qkeys"].items():
        if name in ("dev", "cal", "cand"):
            continue
        for qn, an, _ in v:
            ex.add((qn, an))
            tx.add(qn)
    return ex, tx


def test_hashes():
    keys = np.load(os.path.join(WORK, "keys.npy"))
    masks = np.load(os.path.join(WORK, "masks.npy"))
    return keys[(masks & np.uint64(TEST_BITS)) != 0]


def _file_items(path):
    hs = []
    qk = []
    ids = []
    for r in jl_iter(path):
        h, _, _, _ = fp.items(r["doc"])
        hs.append(np.unique(h))
        ids.append(r["id"])
        for q in r["questions"]:
            qk.append(
                (
                    fp.norm_str(q["text"]),
                    "|".join(sorted(fp.norm_str(r["doc"][a:b]) for a, b in q["spans"])),
                    len(q["spans"]),
                )
            )
    return (np.unique(np.concatenate(hs)) if hs else np.zeros(0, np.uint64)), qk, ids


def _pool_dev(name):
    out = []
    with open(os.path.join(POOLS, name, "pool.jsonl"), encoding="utf-8") as f:
        for line in f:
            if '"split": "dev"' not in line:
                continue
            r = json.loads(line)
            if r["split"] == "dev":
                out.append(r)
    return name, out


def build_heldout_index():
    """Indexes every assembled test file, dev, cal, and the dev split of the pools not yet in dev or cal (written as
    cand_dev.jsonl, the candidate dev pool)."""
    os.makedirs(WORK, exist_ok=True)
    tests = sorted(glob.glob(os.path.join(ASSEMBLED, "test", "*.jsonl")))
    files = [os.path.basename(p)[:-6] for p in tests] + ["dev", "cal"]
    paths = tests + [os.path.join(ASSEMBLED, "dev.jsonl"), os.path.join(ASSEMBLED, "cal.jsonl")]
    with ProcessPoolExecutor(14) as ex:
        futs = [
            ex.submit(_pool_dev, n)
            for n in sorted(os.listdir(POOLS))
            if n != "pile_ner" and not n.startswith("ood_") and n != "faitheval"
        ]
        res = list(ex.map(_file_items, paths))
        pools = dict(fu.result() for fu in futs)
    have = {r for _, _, ids in res[-2:] for r in ids}
    cand = [r for v in pools.values() for r in v if r["id"] not in have]
    logger.info("candidate dev pool docs %d %s", len(cand), {n: len(v) for n, v in pools.items()})
    cpath = os.path.join(WORK, "cand_dev.jsonl")
    with open(cpath, "w", encoding="utf-8") as f:
        for r in cand:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    res.append(_file_items(cpath))
    files.append("cand")
    allh = np.concatenate([x[0] for x in res])
    allm = np.concatenate(
        [np.full(len(x[0]), np.uint64(1) << np.uint64(i), dtype=np.uint64) for i, x in enumerate(res)]
    )
    o = np.argsort(allh, kind="stable")
    allh = allh[o]
    allm = allm[o]
    gi = np.nonzero(np.concatenate(([True], allh[1:] != allh[:-1])))[0]
    keys = allh[gi]
    np.save(os.path.join(WORK, "keys.npy"), keys)
    np.save(os.path.join(WORK, "masks.npy"), np.bitwise_or.reduceat(allm, gi))
    with open(os.path.join(WORK, "heldq.pkl"), "wb") as f:
        pickle.dump(
            {
                "files": files,
                "qkeys": {n: x[1] for n, x in zip(files, res, strict=False)},
                "ids": {n: x[2] for n, x in zip(files, res, strict=False)},
            },
            f,
        )
    logger.info("table %d files %s", len(keys), files)


_table = {}


def _scan_chunk(a):
    path, s, e, kp, mp = a
    if not _table:
        _table.update(keys=np.load(kp), masks=np.load(mp))
    keys, masks = _table["keys"], _table["masks"]
    docs, di, hs, ss, es, ks, ms = [], [], [], [], [], [], []
    for off, r in read_lines_range(path, s, e):
        h, st, en, kd = fp.items(r["doc"])
        i = len(docs)
        docs.append((off, len(r["doc"]), len(fp.paragraph_cover(r["doc"])), len(h), r["id"], r["src"]))
        if len(h):
            pos, m = fp.lookup(keys, h)
            if m.any():
                di.append(np.full(int(m.sum()), i, np.int32))
                hs.append(h[m])
                ss.append(st[m])
                es.append(en[m])
                ks.append(kd[m])
                ms.append(masks[pos[m]])

    def cat(parts, dt):
        return np.concatenate(parts) if parts else np.zeros(0, dt)

    return {
        "docs": docs,
        "di": cat(di, np.int32),
        "h": cat(hs, np.uint64),
        "s": cat(ss, np.int64),
        "e": cat(es, np.int64),
        "k": cat(ks, np.int8),
        "m": cat(ms, np.uint64),
    }


def scan(path, out, kp=None, mp=None, nchunk=140):
    """Pickles and returns dict(docs=[(offset, chars, paragraphs, items, id, src)], and per hit: di document index,
    h hash, s/e interval, k kind, m table mask). The table defaults to the held-out index."""
    kp = kp or os.path.join(WORK, "keys.npy")
    mp = mp or os.path.join(WORK, "masks.npy")
    with ProcessPoolExecutor(14) as ex:
        res = list(ex.map(_scan_chunk, [(path, s, e, kp, mp) for s, e in byte_ranges(path, nchunk)]))
    base = 0
    out_ = {"docs": [], "di": [], "h": [], "s": [], "e": [], "k": [], "m": []}
    for r in res:
        out_["docs"] += r["docs"]
        out_["di"].append(r["di"] + base)
        for k in "hsekm":
            out_[k].append(r[k])
        base += len(r["docs"])
    for k in ("di", "h", "s", "e", "k", "m"):
        out_[k] = np.concatenate(out_[k])
    with open(out, "wb") as f:
        pickle.dump(out_, f, protocol=4)
    logger.info("scanned %s %d docs %d hits", path, len(out_["docs"]), len(out_["h"]))
    return out_


def build_table(jsonl, outkeys, outmasks):
    """A single-bit table of every fingerprint of a JSONL file."""
    k = np.unique(np.concatenate([fp.items(r["doc"])[0] for r in jl_iter(jsonl)]))
    np.save(outkeys, k)
    np.save(outmasks, np.ones(len(k), np.uint64))


def doc_hit_intervals(jsonl, bad):
    """Returns byte offset -> int64 (n, 2) intervals of the document items whose hash is in the sorted array ``bad``."""
    out = {}
    for off, r in read_lines_range(jsonl, 0, os.path.getsize(jsonl) + 1):
        h, s, e, _ = fp.items(r["doc"])
        _, m = fp.lookup(bad, h)
        if m.any():
            out[off] = np.stack([s[m], e[m]], 1)
    return out
