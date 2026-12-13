"""Document fingerprints for overlap detection, deterministic across processes. Per document: content-selected 200-char
windows of the whitespace and case normalised text (about one per 16 characters, polynomial hash), and an exact hash of
every normalised blank-line paragraph of at least 60 characters plus the whole normalised document. Each item carries
its [start, end) interval in original document characters."""

import hashlib
import re

import numpy as np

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


def items(doc):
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


def lookup(sorted_keys, h):
    """Returns (positions in ``sorted_keys``, mask of the hashes of ``h`` found there)."""
    pos = np.searchsorted(sorted_keys, h)
    pos[pos >= len(sorted_keys)] = 0
    return pos, np.asarray(sorted_keys[pos]) == h
