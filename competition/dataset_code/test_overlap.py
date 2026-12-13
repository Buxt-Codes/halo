"""Train documents to drop before resampling: a near-duplicate of a test document (at least half of at least 10 sampled
8-word shingles shared), or one sharing a test question's text with at least 50% 6-gram document overlap. Writes the md5
of each flagged document to work/test_overlap_doc_md5.txt.

The shingles are sampled through Python's salted ``hash``, so a rerun flags nearly but not exactly the same documents;
test_overlap_doc_md5.txt beside this module is the list the released train was built with."""

import collections
import glob
import hashlib
import json
import logging
import multiprocessing
import os
import re

from records import DATASET, WORK

logger = logging.getLogger(__name__)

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
    with open(os.path.join(WORK, "test_overlap_doc_md5.txt"), "w") as f:
        f.write("\n".join(sorted({r[1] for r in rows})) + "\n")
    logger.info("%d train docs flagged; %d questions", len(rows), sum(r[3] for r in rows))
    logger.info("%s", collections.Counter((r[0], r[2]) for r in rows).most_common())
