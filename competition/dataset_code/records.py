"""Shared pieces of the GemmaSpan-data build: folder layout, JSONL io, document hashes and Gemma token counts.

A record is {id, src, doc, group, questions: [{text, spans: [[char_start, char_end]], answerable}], n_tok}.
"""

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

from transformers import AutoTokenizer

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
