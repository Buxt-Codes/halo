"""Per-source pools: load a source, apply label hygiene, dedupe (doc, question) pairs, assign the split and count Gemma
tokens. Writes work/pools/<source>/pool.jsonl and stats.json; a pool whose stats.json exists is skipped."""

import collections
import json
import logging
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import sources
from records import POOLS, full_hash, jl_iter, tokenise_batch

logger = logging.getLogger(__name__)


def hygiene_counted(rec, strict, st):
    """Returns the record's valid questions, counting every dropped one by reason in ``st``."""
    doc = rec["doc"]
    d = len(doc)
    keep = []
    seen = set()
    for q in rec["questions"]:
        text = q["text"].strip()
        if len(text) < 3:
            st["q_empty_text"] += 1
            continue
        sp = sorted(map(tuple, q["spans"]))
        if any(not (0 <= a < b <= d) for a, b in sp):
            st["q_bad_offset"] += 1
            continue
        if any(not doc[a:b].strip() for a, b in sp):
            st["q_blank_span"] += 1
            continue
        if any(sp[i][1] > sp[i + 1][0] for i in range(len(sp) - 1)):
            st["q_overlapping_spans"] += 1
            continue
        if strict and sp and sources.ambiguous(doc, sp):
            st["q_ambiguous_answer_elsewhere"] += 1
            continue
        if text in seen:
            st["q_dup_in_doc"] += 1
            continue
        seen.add(text)
        keep.append({"text": text, "spans": [list(x) for x in sp], "answerable": bool(sp)})
    return keep


def build_pool(name, force=False):
    pool_dir = os.path.join(POOLS, name)
    outp = os.path.join(pool_dir, "pool.jsonl")
    stp = os.path.join(pool_dir, "stats.json")
    if os.path.exists(stp) and not force:
        with open(stp) as f:
            return json.load(f)
    sources.adapter_drops.clear()
    spec = sources.REGISTRY[name]
    st = collections.Counter()
    seen = set()
    t0 = time.time()
    os.makedirs(pool_dir, exist_ok=True)
    tmp = outp + ".tmp"
    test_only = name in sources.TEST_ONLY
    with open(tmp, "w", encoding="utf-8") as f:

        def sink(recs):
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        batch = []
        for rec in spec.load(limit=None):
            st["raw_docs"] += 1
            st["raw_q"] += len(rec["questions"])
            if not rec["doc"].strip():
                st["q_empty_doc"] += len(rec["questions"])
                continue
            qs = hygiene_counted(rec, spec.strict_occ, st)
            dh = full_hash(rec["doc"])
            qs2 = []
            for q in qs:
                k = (dh, q["text"])
                if k in seen:
                    st["q_dup_doc_question"] += 1
                    continue
                seen.add(k)
                qs2.append(q)
            if not qs2:
                continue
            split = "test" if test_only else sources.split_of({**rec, "questions": qs2}, spec)
            batch.append(
                {
                    "id": rec["id"],
                    "src": name,
                    "doc": rec["doc"],
                    "group": rec["group"],
                    "split": split,
                    "questions": qs2,
                }
            )
            if len(batch) >= 256:
                sink(tokenise_batch(batch, st))
                batch = []
        if batch:
            sink(tokenise_batch(batch, st))
    os.replace(tmp, outp)
    if os.path.exists(os.path.join(pool_dir, "FAILED.json")):
        os.remove(os.path.join(pool_dir, "FAILED.json"))
    c = collections.Counter()
    docs = collections.Counter()
    for r in jl_iter(outp):
        docs[r["split"]] += 1
        c[r["split"]] += len(r["questions"])
    st.update(sources.adapter_drops)
    st = dict(st)
    st.update(docs=dict(docs), q=dict(c), kept_q=sum(c.values()), seconds=round(time.time() - t0, 1))
    with open(stp, "w") as f:
        json.dump(st, f, indent=1)
    logger.info("POOL %s %s", name, json.dumps(st))
    return st


def build_pools(names=None, workers=10, force=False):
    """Builds the pools of ``names`` (every registered source by default) in parallel processes; a failed source
    writes FAILED.json in its pool folder."""
    names = names or [n for n in sources.SOURCE_ORDER if n in sources.REGISTRY]
    with ProcessPoolExecutor(workers) as ex:
        fut = {ex.submit(build_pool, n, force): n for n in names}
        for fu in as_completed(fut):
            try:
                fu.result()
            except Exception as e:
                logger.error("POOL FAILED %s %r\n%s", fut[fu], e, traceback.format_exc())
                with open(os.path.join(POOLS, fut[fu], "FAILED.json"), "w") as f:
                    json.dump({"failed": repr(e)}, f)
