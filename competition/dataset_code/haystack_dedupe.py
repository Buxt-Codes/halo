"""Haystack filler dedupe: splits each train haystack document into its needle units and filler blocks, assigns every
block hash (exact plus 200-char windows) to its earliest occurrence, with the test haystack files and the needle texts
first, and writes hay_rem.pkl: byte offset -> filler intervals to remove because their text appears earlier."""

import collections
import json
import logging
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import fingerprints as fp
import numpy as np
from records import ASSEMBLED, POOLS, WORK, byte_ranges, jl_iter, read_lines_range

logger = logging.getLogger(__name__)


def _pool_pick(a):
    name, wanted = a
    out = {}
    with open(os.path.join(POOLS, name, "pool.jsonl"), encoding="utf-8") as f:
        for line in f:
            i = line.split('"', 4)[3]
            if i in wanted:
                out[i] = json.loads(line)["doc"]
    return out


def split_blocks(text, base=0):
    """Returns [(start, end)] of the non-empty blank-line separated pieces of ``text``, offset by ``base``."""
    out = []
    pos = 0
    for piece in text.split("\n\n"):
        if piece.strip():
            out.append((base + pos, base + pos + len(piece)))
        pos += len(piece) + 2
    return out


def block_hashes(t):
    """Exact normalised hash plus the 200-char window hashes of one block."""
    return np.concatenate([np.array([fp.text_hash(fp.norm_str(t))], np.uint64), fp.items(t)[0]])


def _hay_chunk(a):
    path, s, e, needles = a
    res = []
    for off, r in read_lines_range(path, s, e):
        if r["src"] != "haystack":
            continue
        doc = r["doc"]
        rng = []
        miss = 0
        for t in needles[r["id"]]:
            i = doc.find(t)
            if i < 0:
                miss += 1
            else:
                rng.append((i, i + len(t)))
        rng.sort()
        blocks = []
        pos = 0
        for a_, b_ in rng + [(len(doc), len(doc))]:
            if a_ > pos:
                blocks += split_blocks(doc[pos:a_], pos)
            pos = max(pos, b_)
        res.append((off, r["id"], blocks, rng, miss, [block_hashes(doc[a_:b_]) for a_, b_ in blocks]))
    return res


def _test_block_hashes(path):
    hs = []
    for r in jl_iter(path):
        for a, b in split_blocks(r["doc"]):
            hs.append(block_hashes(r["doc"][a:b]))
    return np.unique(np.concatenate(hs))


def _needle_hashes(texts):
    hs = []
    for t in texts:
        for a, b in split_blocks(t):
            hs.append(block_hashes(t[a:b]))
    return np.unique(np.concatenate(hs)) if hs else np.zeros(0, np.uint64)


def dedupe_haystack_filler():
    trainpath = os.path.join(ASSEMBLED, "train.jsonl")
    hayrecs = {}
    with open(trainpath, "rb") as f:
        for line in f:
            if b'"needles"' not in line:
                continue
            r = json.loads(line)
            if r["src"] == "haystack":
                hayrecs[r["id"]] = r["needles"]
    wanted = collections.defaultdict(set)
    for v in hayrecs.values():
        for n in v:
            wanted[n.split(":")[0]].add(n)
    texts = {}
    with ProcessPoolExecutor(14) as ex:
        for d in ex.map(_pool_pick, [(n, wanted[n]) for n in wanted]):
            texts.update(d)
    allneedles = {n for v in hayrecs.values() for n in v}
    logger.info(
        "hay docs %d needle ids %d found %d", len(hayrecs), len(allneedles), sum(n in texts for n in allneedles)
    )
    needles = {k: [texts[n] for n in v if n in texts] for k, v in hayrecs.items()}
    with ProcessPoolExecutor(14) as ex:
        chunks = byte_ranges(trainpath, 140)
        res = [x for part in ex.map(_hay_chunk, [(trainpath, s, e, needles) for s, e in chunks]) for x in part]
        nh = ex.submit(_needle_hashes, list(texts.values()))
        th = [
            ex.submit(_test_block_hashes, os.path.join(ASSEMBLED, "test", n + ".jsonl"))
            for n in ("haystack_grid", "haystack_64k")
        ]
        prior_n = nh.result()
        prior_t = np.unique(np.concatenate([x.result() for x in th]))
    res.sort(key=lambda x: x[0])
    hs = [prior_t, prior_n]
    bid = [np.full(len(prior_t), -2, np.int64), np.full(len(prior_n), -1, np.int64)]
    k = 0
    for x in res:
        for h in x[5]:
            hs.append(h)
            bid.append(np.full(len(h), k, np.int64))
            k += 1
    hs = np.concatenate(hs)
    bid = np.concatenate(bid)
    o = np.lexsort((bid, hs))
    hs = hs[o]
    bid = bid[o]
    first = np.concatenate(([True], hs[1:] != hs[:-1]))
    fb = bid[np.nonzero(first)[0]][np.cumsum(first) - 1]
    dup_block = np.zeros(k, bool)
    dup_block[np.unique(bid[(bid != fb) & (bid >= 0)])] = True
    rem = {}
    st = collections.Counter()
    k = 0
    for off, _, blocks, _, _, _ in res:
        iv = []
        for a, b in blocks:
            if dup_block[k]:
                iv.append((a, b + 2))
                st["dup_blocks"] += 1
                st["dup_chars"] += b - a
            k += 1
        st["blocks"] += len(blocks)
        if iv:
            rem[off] = iv
            st["docs_with_removed_filler"] += 1
    st["docs"] = len(res)
    with open(os.path.join(WORK, "hay_rem.pkl"), "wb") as f:
        pickle.dump({"rem": rem}, f)
    logger.info("haystack filler dedupe %s", dict(st))
