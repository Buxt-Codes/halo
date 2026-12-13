"""Finds and removes test leaks in the assembled train. It fingerprints every held-out document, cuts leaked
paragraphs or drops the document, removes repeated haystack filler and leaked questions, then tops train up with
Pile-NER documents that pass the same checks."""

import bisect
import collections
import glob
import json
import logging
import os
import pickle
import random
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from common import (
    ASSEMBLED,
    MAX_TOKENS,
    POOLS,
    WORK,
    byte_ranges,
    concat_parts,
    fingerprints,
    jl_iter,
    lookup_hashes,
    norm_str,
    paragraph_cover,
    read_lines_range,
    spans_reach_tokens,
    text_hash,
    tokenizer,
    uniform_hash,
)

logger = logging.getLogger(__name__)


# Held-out fingerprint index: one mask bit per held-out file, every test file first, then dev, cal and the
# candidate dev pool.

TEST_BITS = (1 << 31) - 1  # mask bits of the test files, which come first in the table


def _question_texts(a):
    p, s, e = a
    c = collections.Counter()
    for _, r in read_lines_range(p, s, e):
        for t in {norm_str(q["text"]) for q in r["questions"]}:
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
        h, _, _, _ = fingerprints(r["doc"])
        hs.append(np.unique(h))
        ids.append(r["id"])
        for q in r["questions"]:
            qk.append(
                (
                    norm_str(q["text"]),
                    "|".join(sorted(norm_str(r["doc"][a:b]) for a, b in q["spans"])),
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
        h, st, en, kd = fingerprints(r["doc"])
        i = len(docs)
        docs.append((off, len(r["doc"]), len(paragraph_cover(r["doc"])), len(h), r["id"], r["src"]))
        if len(h):
            pos, m = lookup_hashes(keys, h)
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
    k = np.unique(np.concatenate([fingerprints(r["doc"])[0] for r in jl_iter(jsonl)]))
    np.save(outkeys, k)
    np.save(outmasks, np.ones(len(k), np.uint64))


def doc_hit_intervals(jsonl, bad):
    """Returns byte offset -> int64 (n, 2) intervals of the document items whose hash is in the sorted array ``bad``."""
    out = {}
    for off, r in read_lines_range(jsonl, 0, os.path.getsize(jsonl) + 1):
        h, s, e, _ = fingerprints(r["doc"])
        _, m = lookup_hashes(bad, h)
        if m.any():
            out[off] = np.stack([s[m], e[m]], 1)
    return out


# Repeated haystack filler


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
    return np.concatenate([np.array([text_hash(norm_str(t))], np.uint64), fingerprints(t)[0]])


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


# Leak repair

GENERIC = set(
    "now one two three four five six seven eight nine ten eleven twelve first second third yes no not the and for are "
    "was has his her its who how why can may new old all any day year time war man men red blue green black white gold".split()
)
TRIVIA = ("mrqa_triviaqa", "mrqa_searchqa")

_state = {}  # per worker: leak intervals, filler removals, question keys and the sorted bad hashes of its chunk


def is_generic(s):
    s = norm_str(s).strip(" .,;:\"'()[]-")
    return len(s) <= 3 or re.fullmatch(r"\d{1,2}(st|nd|rd|th)?", s) is not None or s in GENERIC


def merge_intervals(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def build_remap(doc, rem):
    """Removes the sorted, merged intervals ``rem``; returns (new doc, map of an old span to its new span or None when
    the span is not whole inside one kept segment)."""
    segs = []
    pos = 0
    npos = 0
    for a, b in rem:
        if a > pos:
            segs.append((pos, a, npos))
            npos += a - pos
        pos = max(pos, b)
    if pos < len(doc):
        segs.append((pos, len(doc), npos))
    new = "".join(doc[s:e] for s, e, _ in segs)
    starts = [s for s, _, _ in segs]

    def mp(a, b):
        i = bisect.bisect_right(starts, a) - 1
        if i < 0:
            return None
        s, e, n = segs[i]
        if b > e:
            return None
        return [n + a - s, n + b - s]

    return new, mp


def ambiguous_hay(doc, low, spans):
    """True when a labelled answer also occurs as an unlabelled whole word elsewhere in the haystack."""
    c = collections.Counter(doc[a:b].strip().lower() for a, b in spans)
    for t, n in c.items():
        if not t:
            continue
        if low.count(t) == n:
            continue
        if len(re.findall(r"(?<!\w)" + re.escape(t) + r"(?!\w)", low)) > n:
            return True
    return False


def _hits_in(doc):
    bad = _state.get("bad")
    if bad is None:
        return None
    h, s, e, _ = fingerprints(doc)
    if not len(h):
        return None
    _, m = lookup_hashes(bad, h)
    return np.stack([s[m], e[m]], 1) if m.any() else None


def _leak_paragraphs(cur, hits, st, src, first):
    """Returns the paragraph covers to remove, or None when the document must be dropped: surgery only for documents of
    at least 8 paragraphs with few hit paragraphs or under 5% hit text."""
    cover = paragraph_cover(cur)
    starts = [c[0] for c in cover]
    npara = len(cover)
    lp = set()
    for s_, e_ in hits.tolist():
        lo = max(bisect.bisect_right(starts, s_) - 1, 0)
        hi = min(max(bisect.bisect_left(starts, e_) - 1, lo), npara - 1)
        lp.update(range(lo, hi + 1))
    frac = sum(b - a for a, b in merge_intervals([tuple(x) for x in hits.tolist()])) / max(len(cur), 1)
    surg = npara >= 8 and (len(lp) <= max(2, int(0.15 * npara)) or frac < 0.05)
    st[f"leak_{'first' if first else 'junction'}_round|{src}|{'surgery' if surg else 'drop'}"] += 1
    if not surg:
        return None
    st[f"leak_surgery_paras|{src}"] += len(lp)
    return [cover[i] for i in sorted(lp)]


def _drop(st, src, nq0):
    st[f"leak_drop_docs|{src}"] += 1
    st[f"leak_drop_rows|{src}"] += nq0


def process(off, r, st):
    """Repairs one record; returns it (n_tok reset to None when its text changed) or None when it is dropped."""
    doc0 = r["doc"]
    src = r["src"]
    nq0 = len(r["questions"])
    hits = _state["leakiv"].get(off)
    pending = list(_state["hayrem"].get(off, []))
    if pending:
        st[f"hay_filler_blocks_removed|{src}"] += len(pending)
    cur = doc0
    state = [[q, [list(x) for x in q["spans"]], True] for q in r["questions"]]
    titles = []
    rounds = 0
    edited = False
    while True:
        leak_removed = []
        if hits is not None and len(hits):
            lr = _leak_paragraphs(cur, hits, st, src, rounds == 0)
            if lr is None:
                _drop(st, src, nq0)
                return None
            leak_removed = lr
        allrem = merge_intervals(pending + leak_removed)
        if not allrem:
            break
        new, mp = build_remap(cur, allrem)
        if len(new.strip()) < 20:
            _drop(st, src, nq0)
            return None
        if leak_removed and src in ("musique", "mrqa_hotpot"):
            for a_, b_ in merge_intervals(leak_removed):
                t = re.split(r"\n| \[SEP\] ", cur[a_:b_].strip(), maxsplit=1)[0]
                t = re.sub(r"\s*\(.*?\)\s*", " ", t).strip().lower()
                if len(t) >= 4:
                    titles.append(t)
        for stt in state:
            if not stt[2] or not stt[1]:
                continue
            ns = [mp(a_, b_) for a_, b_ in stt[1]]
            if any(x is None for x in ns):
                stt[2] = False
                st[f"q_span_in_removed_region|{src}"] += 1
                continue
            for (a_, b_), (c_, d_) in zip(stt[1], ns, strict=False):
                assert new[c_:d_] == cur[a_:b_]
            stt[1] = ns
        cur = new
        edited = True
        pending = []
        rounds += 1
        hits = _hits_in(cur)
        if hits is None or not len(hits):
            break
        if rounds >= 5:
            _drop(st, src, nq0)
            return None
    new = cur
    low = new.lower() if src == "haystack" else None
    tk = _state["tk"]
    qs = []
    for q, nsp, alive in state:
        if not alive:
            continue
        qsrc = q.get("src", src)
        qn = norm_str(q["text"])
        if titles and nsp and any(t in qn for t in titles):
            st[f"q_multihop_support_removed|{src}"] += 1
            continue
        k = (qn, "|".join(sorted(norm_str(new[a:b]) for a, b in nsp)))
        if qn in tk["templ"]:
            st[f"q_templated_text_exempt|{qsrc}"] += 1
        elif k in tk["exact"]:
            st[f"q_leak_exact_text_answer|{qsrc}"] += 1
            continue
        elif len(qn) >= 40 and qn in tk["text"]:
            st[f"q_leak_same_text40|{qsrc}"] += 1
            continue
        elif q.get("derived") in ("xdoc_neg", "xdoc_neg_hay") and qn in tk["text"]:
            st[f"q_leak_derived_neg_text|{qsrc}"] += 1
            continue
        elif edited and _state["leakiv"].get(off) is not None and qn in tk["text"]:
            st[f"q_leak_text_on_overlapping_doc|{qsrc}"] += 1
            continue
        if qsrc in TRIVIA and len(nsp) >= 2 and any(is_generic(new[a:b]) for a, b in nsp):
            st[f"q_label_noise_generic_multispan|{qsrc}"] += 1
            continue
        if src == "haystack" and nsp and ambiguous_hay(new, low, nsp):
            st[f"q_hay_answer_elsewhere_unlabelled|{qsrc}"] += 1
            continue
        qq = dict(q, spans=nsp)
        if src == "haystack" and nsp:
            qq["depth"] = round(nsp[0][0] / max(len(new), 1), 3)
        qs.append(qq)
    if not qs:
        st[f"doc_no_questions_left|{src}"] += 1
        return None
    out = dict(r, doc=new, questions=qs)
    if edited:
        out["n_tok"] = None
        st[f"docs_modified|{src}"] += 1
    st[f"rows_out|{src}"] += len(qs)
    st[f"rows_in|{src}"] += nq0
    return out


def _repair_chunk(a):
    path, s, e, outp, leakiv, hayrem, tk, bad_path = a
    _state.update(tk=tk, leakiv=leakiv, hayrem=hayrem, bad=(np.load(bad_path, mmap_mode="r") if bad_path else None))
    st = collections.Counter()
    with open(outp, "w", encoding="utf-8") as f:
        for off, r in read_lines_range(path, s, e):
            o = process(off, r, st)
            if o is not None:
                f.write(json.dumps(o, ensure_ascii=False) + "\n")
    return dict(st)


def repair_file(path, outdir, leakiv, hayrem, testkeys, nchunk=140, bad_path=None):
    """Repairs ``path`` into ``outdir``/part*.jsonl. ``leakiv`` and ``hayrem`` map a byte offset to the leak intervals
    and filler intervals of that document; ``testkeys`` holds the question keys (exact, text, templ); ``bad_path`` the
    sorted hashes a repaired document is scanned against again. Returns the counters."""
    os.makedirs(outdir, exist_ok=True)
    st = collections.Counter()
    ch = byte_ranges(path, nchunk)
    with ProcessPoolExecutor(14) as ex:
        futs = [
            ex.submit(
                _repair_chunk,
                (
                    path,
                    s,
                    e,
                    os.path.join(outdir, f"part{i:03d}.jsonl"),
                    {o: v for o, v in leakiv.items() if s <= o < e},
                    {o: v for o, v in hayrem.items() if s <= o < e},
                    testkeys,
                    bad_path,
                ),
            )
            for i, (s, e) in enumerate(ch)
        ]
        for fu in futs:
            st.update(fu.result())
    return st


def _tokenise_part(a):
    src, dst = a
    st = collections.Counter()
    with open(src, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    todo = [r for r in recs if not r.get("n_tok")]
    if todo:
        enc = tokenizer()([r["doc"] for r in todo], add_special_tokens=False, return_offsets_mapping=True)
        for r, ids, offs in zip(todo, enc["input_ids"], enc["offset_mapping"], strict=False):
            n = len(ids)
            r["n_tok"] = n
            if n > MAX_TOKENS:
                r["questions"] = []
                st["doc_too_long"] += 1
                continue
            starts = [a for a, _ in offs]
            ends = [b for _, b in offs]
            qs = []
            for q in r["questions"]:
                if spans_reach_tokens(q["spans"], starts, ends):
                    qs.append(q)
                else:
                    st["q_span_maps_to_no_token"] += 1
            r["questions"] = qs
    with open(dst, "w", encoding="utf-8") as f:
        for r in recs:
            if r["questions"]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                st["docs_out"] += 1
                st["rows_out"] += len(r["questions"])
            else:
                st["docs_dropped"] += 1
    st["tokenised"] = len(todo)
    return dict(st)


def tokenise_parts(parts, out):
    """Counts Gemma tokens of the records a repair edited, dropping documents over MAX_TOKENS, questions whose span maps
    to no token and records left without questions; writes the same part files under ``out``."""
    os.makedirs(out, exist_ok=True)
    fs = sorted(glob.glob(os.path.join(parts, "part*.jsonl")))
    st = collections.Counter()
    with ProcessPoolExecutor(14) as ex:
        for s in ex.map(_tokenise_part, [(f, os.path.join(out, os.path.basename(f))) for f in fs]):
            st.update(s)
    return st


def repair_train():
    """Repairs the assembled train against the test fingerprints, with the filler removals of hay_rem.pkl."""
    with open(os.path.join(WORK, "scan_train.pkl"), "rb") as f:
        scanned = pickle.load(f)
    leak = (scanned["m"] & np.uint64(TEST_BITS)) != 0
    offs = np.array([d[0] for d in scanned["docs"]], np.int64)
    di = scanned["di"][leak]
    iv = np.stack([scanned["s"][leak], scanned["e"][leak]], 1)
    o = np.argsort(di, kind="stable")
    di = di[o]
    iv = iv[o]
    b = np.nonzero(np.concatenate(([True], di[1:] != di[:-1])))[0]
    e = np.concatenate((b[1:], [len(di)]))
    leakiv = {int(offs[di[i]]): iv[i:j] for i, j in zip(b, e, strict=False)}
    logger.info("leak hits %d", int(leak.sum()))
    with open(os.path.join(WORK, "hay_rem.pkl"), "rb") as f:
        hayrem = pickle.load(f)["rem"]
    ex, tx = load_test_question_keys()
    tk = {"exact": ex, "text": tx, "templ": templated_questions(os.path.join(WORK, "question_docs.pkl"))}
    bad_path = os.path.join(WORK, "test_bad.npy")
    np.save(bad_path, test_hashes())
    parts = os.path.join(WORK, "repair_parts")
    st = repair_file(os.path.join(ASSEMBLED, "train.jsonl"), parts, leakiv, hayrem, tk, bad_path=bad_path)
    logger.info("repair %s", dict(sorted(st.items())))
    tokenised = os.path.join(WORK, "repair_tok")
    logger.info("tokenise %s", dict(tokenise_parts(parts, tokenised)))
    concat_parts(tokenised, os.path.join(WORK, "core_train.jsonl"))


# Pile-NER top-up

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
    st = repair_file(cp, os.path.join(WORK, "pile_parts"), iv, {}, tk, nchunk=28, bad_path=bad_path)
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
        hh = set(fingerprints(r["doc"])[0].tolist())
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


def build_index():
    build_heldout_index()
    train = os.path.join(ASSEMBLED, "train.jsonl")
    count_question_docs(train, os.path.join(WORK, "question_docs.pkl"))
    scan(train, os.path.join(WORK, "scan_train.pkl"))


def clean():
    build_index()
    dedupe_haystack_filler()
    repair_train()
    add_pile_ner()
