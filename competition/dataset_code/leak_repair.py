"""Leak repair of a JSONL file against held-out fingerprints in one pass per document: paragraph surgery or a drop where
held-out text appears, removal of duplicate haystack filler, question-level leak rules, generic TriviaQA/SearchQA
multi-span labels and haystack answers that also occur unlabelled. ``repair_train`` applies it to the assembled train
and writes core_train.jsonl."""

import bisect
import collections
import glob
import json
import logging
import os
import pickle
import re
from concurrent.futures import ProcessPoolExecutor

import fingerprints as fp
import numpy as np
from overlap_index import TEST_BITS, load_test_question_keys, templated_questions, test_hashes
from records import (
    ASSEMBLED,
    MAX_TOKENS,
    WORK,
    byte_ranges,
    concat_parts,
    read_lines_range,
    spans_reach_tokens,
    tokenizer,
)

logger = logging.getLogger(__name__)

GENERIC = set(
    "now one two three four five six seven eight nine ten eleven twelve first second third yes no not the and for are "
    "was has his her its who how why can may new old all any day year time war man men red blue green black white gold".split()
)
TRIVIA = ("mrqa_triviaqa", "mrqa_searchqa")

_state = {}  # per worker: leak intervals, filler removals, question keys and the sorted bad hashes of its chunk


def is_generic(s):
    s = fp.norm_str(s).strip(" .,;:\"'()[]-")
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
    h, s, e, _ = fp.items(doc)
    if not len(h):
        return None
    _, m = fp.lookup(bad, h)
    return np.stack([s[m], e[m]], 1) if m.any() else None


def _leak_paragraphs(cur, hits, st, src, first):
    """Returns the paragraph covers to remove, or None when the document must be dropped: surgery only for documents of
    at least 8 paragraphs with few hit paragraphs or under 5% hit text."""
    cover = fp.paragraph_cover(cur)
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
        qn = fp.norm_str(q["text"])
        if titles and nsp and any(t in qn for t in titles):
            st[f"q_multihop_support_removed|{src}"] += 1
            continue
        k = (qn, "|".join(sorted(fp.norm_str(new[a:b]) for a, b in nsp)))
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


def run(path, outdir, leakiv, hayrem, testkeys, nchunk=140, bad_path=None):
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
    st = run(os.path.join(ASSEMBLED, "train.jsonl"), parts, leakiv, hayrem, tk, bad_path=bad_path)
    logger.info("repair %s", dict(sorted(st.items())))
    tokenised = os.path.join(WORK, "repair_tok")
    logger.info("tokenise %s", dict(tokenise_parts(parts, tokenised)))
    concat_parts(tokenised, os.path.join(WORK, "core_train.jsonl"))
