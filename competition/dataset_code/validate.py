"""Checks the assembled files and writes the counts to work/validation.json. It checks span bounds, answerable flags,
token counts and repeated (document, question) pairs. It also checks for groups or documents shared between train,
dev, cal and the tests, and for negatives whose donor answer appears in the document."""

import collections
import json
import logging
import os
import time

from common import ASSEMBLED, MAX_TOKENS, WORK, doc_hash, full_hash, jl_iter

logger = logging.getLogger(__name__)


def validate():
    t0 = time.time()
    res = collections.OrderedDict()
    fails = []
    files = {"train": "train.jsonl", "dev": "dev.jsonl", "cal": "cal.jsonl"}
    tdir = os.path.join(ASSEMBLED, "test")
    tests = {f[:-6]: os.path.join("test", f) for f in sorted(os.listdir(tdir)) if f.endswith(".jsonl")}
    groups = {}
    hashes = {}
    fullh = {}
    for name, fn in list(files.items()) + list(tests.items()):
        st = collections.Counter()
        seen_pairs = set()
        g_set, h_set, f_set = set(), set(), set()
        for r in jl_iter(os.path.join(ASSEMBLED, fn)):
            st["docs"] += 1
            d = r["doc"]
            if not d.strip():
                st["empty_doc"] += 1
            if name in files and r.get("n_tok", 0) > MAX_TOKENS:
                st["n_tok_over_32768"] += 1
            if not r.get("n_tok"):
                st["missing_n_tok"] += 1
            h = full_hash(d)
            f_set.add(h)
            for q in r["questions"]:
                st["q"] += 1
                if bool(q["spans"]) != bool(q["answerable"]):
                    st["answerable_flag_mismatch"] += 1
                for a, b in q["spans"]:
                    if not (0 <= a < b <= len(d)) or not d[a:b].strip():
                        st["bad_span"] += 1
                    else:
                        st["span_ok"] += 1
                sp = sorted(map(tuple, q["spans"]))
                if any(sp[i][1] > sp[i + 1][0] for i in range(len(sp) - 1)):
                    st["overlapping_spans"] += 1
                k = (h, q["text"])
                if k in seen_pairs:
                    st["dup_doc_question_pairs"] += 1
                seen_pairs.add(k)
            g_set.add(r["group"])
            h_set.add(doc_hash(d))
        res[name] = dict(st)
        groups[name] = g_set
        hashes[name] = h_set
        fullh[name] = f_set
        if (
            st["bad_span"]
            or st["empty_doc"]
            or st["n_tok_over_32768"]
            or st["dup_doc_question_pairs"]
            or st["answerable_flag_mismatch"]
            or st["missing_n_tok"]
        ):
            fails.append((name, dict(st)))
        logger.info("validated %s %s", name, dict(st))
    leaks = {}
    for t in tests:
        if t.startswith("haystack"):
            continue
        for n in ("train", "dev", "cal"):
            lg = len(groups[n] & groups[t])
            lh = len(hashes[n] & hashes[t])
            lf = len(fullh[n] & fullh[t])
            if lg or lh or lf:
                leaks[f"{n}~{t}"] = {"groups": lg, "doc_hash": lh, "full_doc": lf}
    for t in ("haystack_grid", "haystack_64k"):
        for n in ("train", "dev", "cal"):
            lf = len(fullh[n] & fullh[t])
            if lf:
                leaks[f"{n}~{t}"] = {"full_doc": lf}
    for n in ("dev", "cal"):
        lg = len({g for g in groups[n] & groups["train"] if not g.startswith("hay:")})
        lh = len(hashes[n] & hashes["train"])
        if lg or lh:
            leaks[f"train~{n}"] = {"groups": lg, "doc_hash": lh}
    res["leakage_train_dev_cal_vs_tests"] = leaks
    if leaks:
        fails.append(("leak", leaks))
    bad = collections.Counter()
    chk = 0
    for r in jl_iter(os.path.join(ASSEMBLED, "train.jsonl")):
        low = None
        for q in r["questions"]:
            if q.get("derived") in ("xdoc_neg", "xdoc_neg_hay", "evidence_removed"):
                low = low or r["doc"].lower()
                chk += 1
                if not q.get("donor_answers") or any(a and a.lower() in low for a in q["donor_answers"]):
                    bad[q["derived"]] += 1
    res["derived_negative_check"] = {"checked": chk, "answer_present_in_doc": dict(bad)}
    if bad:
        fails.append(("neg", dict(bad)))
    res["ok"] = not fails
    res["failures"] = fails
    res["seconds"] = round(time.time() - t0)
    with open(os.path.join(WORK, "validation.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)
    logger.info("VALIDATION %s", "OK" if not fails else f"FAILED {fails}")
    return res
