"""Helpers shared by every build stage. They cover the folder layout, JSONL files, document hashes and Gemma token
counts. They also hold the document fingerprints that find overlap between splits."""

import bisect
import collections
import functools
import glob
import hashlib
import json
import os
import re
import shutil
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from transformers import AutoTokenizer

# Paths, JSONL and hashes

ROOT = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(ROOT, "work")
POOLS = os.path.join(WORK, "pools")
FILLER = os.path.join(WORK, "filler")
RAW = os.path.join(WORK, "raw")
ASSEMBLED = os.path.join(WORK, "assembled")
DATASET = os.path.join(ROOT, "dataset")
TOKENIZER = "google/gemma-4-E2B"
MAX_TOKENS = 32768

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def uniform_hash(s):
    """Deterministic uniform [0, 1) draw from a string."""
    return int(hashlib.sha1(s.encode("utf-8")).hexdigest()[:12], 16) / float(16**12)


def doc_hash(doc):
    """Hash of the first 4000 characters of the whitespace and case normalised document."""
    return hashlib.sha1(re.sub(r"\s+", " ", doc.strip().lower())[:4000].encode("utf-8")).hexdigest()[:16]


def full_hash(doc):
    """Hash of the whole whitespace and case normalised document."""
    return hashlib.sha1(re.sub(r"\s+", " ", doc.strip().lower()).encode("utf-8")).hexdigest()[:20]


def jl_iter(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def jl_write(path, recs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def byte_ranges(path, n):
    """Splits a file into ``n`` byte ranges for parallel line readers."""
    sz = os.path.getsize(path)
    step = sz // n + 1
    return [(i * step, min((i + 1) * step, sz)) for i in range(n)]


def read_lines_range(path, s, e):
    """Yields (byte offset, record) for every line whose first byte is in [s, e)."""
    with open(path, "rb") as f:
        f.seek(s)
        if s > 0:
            f.seek(s - 1)
            f.readline()
        while True:
            off = f.tell()
            if off >= e:
                break
            line = f.readline()
            if not line:
                break
            if line.strip():
                yield off, json.loads(line)


def concat_parts(parts, out):
    """Concatenates the ``part*.jsonl`` files of a directory, in name order, into one file."""
    with open(out, "wb") as f:
        for p in sorted(glob.glob(os.path.join(parts, "part*.jsonl"))):
            with open(p, "rb") as g:
                shutil.copyfileobj(g, f, 1 << 24)


@functools.cache
def tokenizer():
    return AutoTokenizer.from_pretrained(TOKENIZER, token=False)


def spans_reach_tokens(spans, starts, ends):
    """True when every character span overlaps at least one token of the offset mapping."""
    n = len(starts)
    for c0, c1 in spans:
        i = bisect.bisect_right(ends, c0)
        if i >= n or starts[i] >= c1:
            return False
    return True


def tokenise_batch(batch, st):
    """Sets n_tok on each record; drops records over MAX_TOKENS or left without questions, and questions whose span maps
    to no token. Drop counts go to the counter ``st``."""
    out = []
    enc = tokenizer()([r["doc"] for r in batch], add_special_tokens=False, return_offsets_mapping=True)
    for r, ids, offs in zip(batch, enc["input_ids"], enc["offset_mapping"], strict=False):
        n = len(ids)
        if n > MAX_TOKENS:
            st["doc_too_long"] += 1
            st["q_in_too_long_docs"] += len(r["questions"])
            continue
        starts = [a for a, _ in offs]
        ends = [b for _, b in offs]
        qs = []
        for q in r["questions"]:
            if spans_reach_tokens(q["spans"], starts, ends):
                qs.append(q)
            else:
                st["q_span_maps_to_no_token"] += 1
        if qs:
            out.append({**r, "n_tok": n, "questions": qs})
    return out


def _tokenise_chunk(recs):
    st = collections.Counter()
    out = tokenise_batch([dict(r) for r in recs], st)
    return out, dict(st)


def tokenise_records(recs, workers=12, chunk=24):
    """Tokenises, in parallel, every record without n_tok (built or edited documents) through ``tokenise_batch``.
    Returns the records that already had n_tok followed by the kept tokenised ones, and the drop counts."""
    todo = [r for r in recs if not r.get("n_tok")]
    done = [r for r in recs if r.get("n_tok")]
    st = collections.Counter()
    chunks = [todo[i : i + chunk] for i in range(0, len(todo), chunk)]
    with ProcessPoolExecutor(workers) as ex:
        for out, s in ex.map(_tokenise_chunk, chunks):
            done += out
            st.update(s)
    return done, st


# Fingerprints: content-selected 200-char windows of the normalised text (about one per 16 characters) and an
# exact hash of every paragraph of at least 60 characters and of the whole document, each with its character interval.

WINDOW = 200
SELECT_MASK = np.uint64(15)
MIN_PARAGRAPH = 60
PRIME = np.uint64(0x100000001B3)
WHITESPACE = np.zeros(12289, dtype=bool)
WHITESPACE[
    [9, 10, 11, 12, 13, 28, 29, 30, 31, 32, 133, 160, 5760] + list(range(8192, 8203)) + [8232, 8233, 8239, 8287, 12288]
] = True
PARA_RE = re.compile(r"\n\s*\n")

_powers = {}


def _pows(n):
    if "pw" not in _powers or len(_powers["pw"]) < n:
        m = 1 << max(18, int(np.ceil(np.log2(n + 1))))
        a = np.full(m, PRIME, dtype=np.uint64)
        a[0] = 1
        b = np.full(m, np.uint64(pow(int(PRIME), -1, 1 << 64)), dtype=np.uint64)
        b[0] = 1
        _powers.update(pw=np.cumprod(a, dtype=np.uint64), pi=np.cumprod(b, dtype=np.uint64))
    return _powers["pw"], _powers["pi"]


def norm_str(s):
    return " ".join(s.lower().split())


def _norm_map(doc):
    """Returns (normalised codepoints as uint32, original char index of each normalised char)."""
    low = doc.lower()
    if len(low) != len(doc):
        low = "".join(ch.lower() if len(ch.lower()) == 1 else ch for ch in doc)
    c = np.frombuffer(low.encode("utf-32-le", "surrogatepass"), dtype=np.uint32)
    ws = np.zeros(len(c), dtype=bool)
    small = c < 12289
    ws[small] = WHITESPACE[c[small]]
    prev = np.empty(len(c), dtype=bool)
    if len(c):
        prev[0] = True
        prev[1:] = ws[:-1]
    keep = ~(ws & prev)
    idx = np.nonzero(keep)[0]
    nc = np.where(ws[idx], 32, c[idx]).astype(np.uint32)
    if len(nc) and nc[-1] == 32:
        nc = nc[:-1]
        idx = idx[:-1]
    return nc, idx


def _mix(w):
    h = w * np.uint64(0x9E3779B97F4A7C15)
    h ^= h >> np.uint64(32)
    h *= np.uint64(0xD6E8FEB86659FD93)
    h ^= h >> np.uint64(29)
    return h


def text_hash(s):
    return np.uint64(
        int.from_bytes(hashlib.blake2b(s.encode("utf-8", "surrogatepass"), digest_size=8).digest(), "little")
        ^ 0x5851F42D4C957F2D
    )


def fingerprints(doc):
    """Returns (hash uint64, start int64, end int64, kind int8: 0 window, 1 paragraph or whole document)."""
    nc, idx = _norm_map(doc)
    n = len(nc)
    hs, ss, es, ks = [], [], [], []
    if n >= WINDOW:
        pw, pi = _pows(n)
        g = np.cumsum(nc.astype(np.uint64) * pw[:n], dtype=np.uint64)
        gp = np.empty(n, dtype=np.uint64)
        gp[0] = 0
        gp[1:] = g[:-1]
        m = n - WINDOW + 1
        with np.errstate(over="ignore"):
            h = _mix((g[WINDOW - 1 :] - gp[:m]) * pi[:m])
        sel = np.nonzero((h & SELECT_MASK) == 0)[0]
        hs.append(h[sel])
        ss.append(idx[sel])
        es.append(idx[sel + WINDOW - 1] + 1)
        ks.append(np.zeros(len(sel), dtype=np.int8))
    paras = []
    pos = 0
    for m_ in PARA_RE.finditer(doc):
        paras.append((pos, m_.start()))
        pos = m_.end()
    paras.append((pos, len(doc)))
    bh, bs, be = [], [], []
    for a, z in paras:
        t = norm_str(doc[a:z])
        if len(t) >= MIN_PARAGRAPH:
            bh.append(text_hash(t))
            bs.append(a)
            be.append(z)
    t = norm_str(doc)
    if len(t) >= 20 and (len(paras) > 1 or not bh):
        bh.append(text_hash(t))
        bs.append(0)
        be.append(len(doc))
    if bh:
        hs.append(np.array(bh, dtype=np.uint64))
        ss.append(np.array(bs, dtype=np.int64))
        es.append(np.array(be, dtype=np.int64))
        ks.append(np.ones(len(bh), dtype=np.int8))
    if not hs:
        return np.zeros(0, np.uint64), np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0, np.int8)
    return (
        np.concatenate(hs),
        np.concatenate(ss).astype(np.int64),
        np.concatenate(es).astype(np.int64),
        np.concatenate(ks),
    )


def paragraph_cover(doc):
    """(start, end) pairs covering the whole document: paragraph i is its body plus the following separator."""
    starts = [0]
    for m in PARA_RE.finditer(doc):
        starts.append(m.end())
    starts.append(len(doc))
    return [(starts[i], starts[i + 1]) for i in range(len(starts) - 1)]


def lookup_hashes(sorted_keys, h):
    """Returns (positions in ``sorted_keys``, mask of the hashes of ``h`` found there)."""
    pos = np.searchsorted(sorted_keys, h)
    pos[pos >= len(sorted_keys)] = 0
    return pos, np.asarray(sorted_keys[pos]) == h
