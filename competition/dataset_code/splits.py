"""Makes the final splits. It builds dev and cal free of overlap with train, the tests and each other, copies the
test files, drops train documents equal to a held-out document, and resamples train by source into
dataset/train.jsonl after removing the documents in exclude_documents.txt."""

import collections
import glob
import hashlib
import json
import logging
import multiprocessing
import os
import random
import re
import shutil
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from clean import (
    build_table,
    doc_hit_intervals,
    load_test_question_keys,
    repair_file,
    scan,
    templated_questions,
    test_hashes,
    tokenise_parts,
)
from common import (
    ASSEMBLED,
    DATASET,
    POOLS,
    ROOT,
    WORK,
    byte_ranges,
    concat_parts,
    fingerprints,
    jl_iter,
    norm_str,
    read_lines_range,
    uniform_hash,
)

logger = logging.getLogger(__name__)


# Dev and cal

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
            qn = norm_str(q["text"])
            ex.add((qn, "|".join(sorted(norm_str(r["doc"][a_:b_]) for a_, b_ in q["spans"]))))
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
    st = repair_file(inp, parts, iv, {}, tk, nchunk=14, bad_path=bp)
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
            h = norm_str(r["doc"])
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
    cal_h = np.unique(np.concatenate([fingerprints(r["doc"])[0] for r in cal]))
    cex, ctx, cgr = file_keys(cp)
    dev = [r for r in dev if not (r["group"] in cgr and not r["group"].startswith("hay:"))]
    _write(dp, dev)
    d2 = _repair_against(dp, cal_h, {"exact": cex, "text": ctx, "templ": templ}, "dev_vs_cal")
    os.makedirs(DATASET, exist_ok=True)
    shutil.copyfile(cp, os.path.join(DATASET, "cal.jsonl"))
    shutil.copyfile(d2, os.path.join(DATASET, "dev.jsonl"))
    logger.info("dev docs %d cal docs %d", sum(1 for _ in jl_iter(d2)), len(cal))


# Test files and the exact-document safety net


def _h64(s):
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8", "surrogatepass"), digest_size=8).digest(), "little")


def _doc_hashes(a):
    p, s, e = a
    return [_h64(norm_str(r["doc"])) for _, r in read_lines_range(p, s, e)]


def write_final_splits():
    os.makedirs(os.path.join(DATASET, "test"), exist_ok=True)
    for f in glob.glob(os.path.join(ASSEMBLED, "test", "*.jsonl")):
        shutil.copyfile(f, os.path.join(DATASET, "test", os.path.basename(f)))
    held = set()
    with ProcessPoolExecutor(14) as ex:
        for p in glob.glob(os.path.join(DATASET, "test", "*.jsonl")) + [
            os.path.join(DATASET, "dev.jsonl"),
            os.path.join(DATASET, "cal.jsonl"),
        ]:
            for x in ex.map(_doc_hashes, [(p, s, e) for s, e in byte_ranges(p, 8)]):
                held.update(x)
    combined = os.path.join(WORK, "train_combined.jsonl")
    with ProcessPoolExecutor(14) as ex:
        chunks = list(ex.map(_doc_hashes, [(combined, s, e) for s, e in byte_ranges(combined, 140)]))
    bad = {i for i, h in enumerate(h for c in chunks for h in c) if h in held}  # line index: chunks keep file order
    dropped = 0
    with (
        open(combined, encoding="utf-8") as f,
        open(os.path.join(WORK, "train_before_resample.jsonl"), "w", encoding="utf-8") as g,
    ):
        for i, line in enumerate(f):
            if i in bad:
                dropped += 1
                continue
            g.write(line)
    logger.info("exact held-out doc safety net dropped %d docs", dropped)


# Test overlap list. The shingles use Python's salted hash, so a rerun flags nearly but not exactly the same
# documents; exclude_documents.txt is the list the released train was built with.

K, MOD = 8, 16
SKIP = {"conll_ner", "ontonotes_ner", "cuad", "contract_nli", "faitheval"}

_test_index = {}  # shingles and question-text map of the test files, set before the worker pool forks


def _shingles(doc):
    w = doc.split()
    if len(w) < K:
        return set()
    hw = [hash(x) for x in w]
    return {hash(tuple(hw[i : i + K])) for i in range(len(w) - K + 1) if hw[i] % MOD == 0}


def _norm_question(t):
    return re.sub(r"\W+", " ", t.lower()).strip()


def _ngrams(doc, k=6):
    w = doc.split()
    return {hash(tuple(w[i : i + k])) for i in range(max(1, len(w) - k + 1))}


def _load_test_index():
    tfp = set()
    tm = collections.defaultdict(list)
    for p in sorted(glob.glob(os.path.join(DATASET, "test", "*.jsonl"))):
        n = os.path.basename(p)[:-6]
        with open(p) as f:
            for line in f:
                r = json.loads(line)
                tfp |= _shingles(r["doc"])
                if n in SKIP:
                    continue
                for q in r["questions"]:
                    tm[hash(_norm_question(q["text"]))].append(r["doc"])
    _test_index.update(tfp=tfp, tm=tm)


def _flag_chunk(a):
    path, s, e = a
    tfp, tm = _test_index["tfp"], _test_index["tm"]
    out = []
    with open(path, "rb") as f:
        f.seek(s)
        if s:
            f.readline()
        while f.tell() < e:
            line = f.readline()
            if not line:
                break
            r = json.loads(line)
            why, cache = None, None
            fps = _shingles(r["doc"])
            if len(fps) >= 10 and len(fps & tfp) / len(fps) >= 0.5:
                why = "doc"
            else:
                for q in r["questions"]:
                    k = hash(_norm_question(q["text"]))
                    if k in tm:
                        cache = cache or _ngrams(r["doc"])
                        for d in tm[k]:
                            t = _ngrams(d)
                            if len(t & cache) / max(1, min(len(t), len(cache))) >= 0.5:
                                why = "qdoc"
                                break
                    if why:
                        break
            if why:
                out.append((r["src"], hashlib.md5(r["doc"].encode()).hexdigest(), why, len(r["questions"])))
    return out


def flag_test_overlap():
    _load_test_index()
    path = os.path.join(WORK, "train_before_resample.jsonl")
    size, n = os.path.getsize(path), 192
    b = [size * i // n for i in range(n + 1)]
    # fork: the workers must share this process's hash seed and test index
    with multiprocessing.get_context("fork").Pool(48) as p:
        rows = [x for r in p.map(_flag_chunk, [(path, b[i], b[i + 1]) for i in range(n)]) for x in r]
    with open(os.path.join(WORK, "exclude_documents.txt"), "w") as f:
        f.write("\n".join(sorted({r[1] for r in rows})) + "\n")
    logger.info("%d train docs flagged; %d questions", len(rows), sum(r[3] for r in rows))
    logger.info("%s", collections.Counter((r[0], r[2]) for r in rows).most_common())


# Resampled train. Span rows pack consecutive windows of 256 records and the trainer has no source weights, so a
# repeat or a cap has to exist as records of the file. The global shuffle spreads the copies of a document, and a
# copy's questions are reshuffled so that it is not a byte-identical record.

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
EXCLUDE_LIST = os.path.join(ROOT, "exclude_documents.txt")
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


def split():
    build_dev_cal()
    write_final_splits()
    flag_test_overlap()
