"""Haystack documents: whole labelled passages (needles) inserted at chosen depths into consume-once filler, with exact
span remapping, plus the held-out haystack test files (a length x depth grid and ~63k-token documents)."""

import bisect
import collections
import hashlib
import logging
import os
import random
import re

from records import ASSEMBLED, FILLER, jl_iter, jl_write, tokenise_records, tokenizer
from sources import ambiguous

logger = logging.getLogger(__name__)

TEST_NEEDLE_SOURCES = (
    "squad2",
    "mrqa_nq",
    "mrqa_newsqa",
    "mrqa_hotpot",
    "adversarial_qa",
    "tydi_goldp",
    "quoref",
    "multispanqa",
    "drop",
    "duorc",
    "ropes",
    "clapnq",
)
FAMILIES = ("wiki", "pg19", "web")


def question_src(r, q):
    return q.get("src", r["src"])


class Stream:
    """Sequential, consume-once filler stream over passages whose title is not banned."""

    def __init__(self, items, banned=frozenset()):
        self.items = [x for x in items if x["title"] not in banned]
        self.i = 0

    def left(self):
        return sum(x["n_tok"] for x in self.items[self.i :])

    @staticmethod
    def pieces(p, max_chars=1400):
        if len(p) <= max_chars:
            return [p]
        out, cur = [], ""
        for sent in re.split(r"(?<=[.!?])\s+", p):
            if cur and len(cur) + len(sent) > max_chars:
                out.append(cur)
                cur = ""
            cur = (cur + " " + sent).strip()
            while len(cur) > 2 * max_chars:
                out.append(cur[:max_chars])
                cur = cur[max_chars:]
        if cur:
            out.append(cur)
        return out

    def take(self, n_tok):
        """Consumes passages until about ``n_tok`` estimated tokens of (piece, est_tokens) blocks, or returns None when
        the stream runs out; the rest of the last passage is discarded."""
        blocks, got = [], 0.0
        while got < n_tok:
            if self.i >= len(self.items):
                return None
            it = self.items[self.i]
            self.i += 1
            ratio = it["n_tok"] / max(len(it["text"]), 1)
            for p in it["text"].split("\n\n"):
                p = p.strip()
                if not p:
                    continue
                for q in self.pieces(p):
                    blocks.append((q, len(q) * ratio))
                    got += len(q) * ratio
                    if got >= n_tok:
                        break
                if got >= n_tok:
                    break
        return blocks


def compose(blocks, units, depths):
    """Inserts whole needle units between filler blocks at relative token depths; returns (doc, start of each unit
    keyed by id(unit))."""
    tot = sum(t for _, t in blocks)
    cum = []
    c = 0.0
    for _, t in blocks:
        c += t
        cum.append(c)
    ins = collections.defaultdict(list)
    for u, d in zip(units, depths, strict=False):
        ins[min(bisect.bisect_left(cum, d * tot), len(blocks))].append(u)
    parts = []
    for i in range(len(blocks) + 1):
        for u in ins.get(i, []):
            parts.append((u["doc"], u))
        if i < len(blocks):
            parts.append((blocks[i][0], None))
    doc, starts, pos = [], {}, 0
    for text, u in parts:
        if u is not None:
            starts[id(u)] = pos
        doc.append(text)
        pos += len(text) + 2
    return "\n\n".join(doc), starts


def build_hay(units, stream, target_tok, depths, rng, stats, neg_pool=None, n_neg=0, name="hay"):
    """One haystack document of about ``target_tok`` tokens holding ``units``, plus up to ``n_neg`` zero-span questions
    from ``neg_pool`` whose answers the document lacks. None when the filler runs out or no question survives."""
    need = sum(u["n_tok"] for u in units)
    blocks = stream.take(max(target_tok - need - 20, 100))
    if blocks is None:
        return None
    doc, starts = compose(blocks, units, depths)
    qs = []
    n_chars = len(doc)
    for u in units:
        o = starts[id(u)]
        for q in u["questions"]:
            sp = [[a + o, b + o] for a, b in q["spans"]]
            if not all(doc[a:b] == u["doc"][c:d] for (a, b), (c, d) in zip(sp, q["spans"], strict=False)):
                stats["hay_remap_fail"] += 1
                continue
            if sp and ambiguous(doc, sp):
                stats["hay_q_dropped_answer_in_filler"] += 1
                continue
            qs.append(
                {
                    "text": q["text"],
                    "spans": sp,
                    "answerable": bool(sp),
                    "src": question_src(u, q),
                    "depth": round(o / n_chars, 3),
                }
            )
    if neg_pool and n_neg:
        low = doc.lower()
        got = 0
        tries = 0
        while got < n_neg and tries < 40:
            tries += 1
            sr, q = neg_pool[rng.randrange(len(neg_pool))]
            ans = [sr["doc"][a:b].lower() for a, b in q["spans"]]
            if (
                not ans
                or any(len(x) < 2 or x in low for x in ans)
                or any(q["text"] == x["text"] for x in qs)
                or len(q["text"].split()) < 4
            ):
                continue
            qs.append(
                {
                    "text": q["text"],
                    "spans": [],
                    "answerable": False,
                    "src": question_src(sr, q),
                    "derived": "xdoc_neg_hay",
                    "depth": None,
                    "donor_answers": [sr["doc"][a:b] for a, b in q["spans"]][:4],
                }
            )
            got += 1
    if not qs:
        return None
    return {
        "id": f"{name}:{hashlib.sha1(doc[:3000].encode()).hexdigest()[:10]}",
        "src": "haystack",
        "doc": doc,
        "group": "hay:" + "|".join(sorted({u["group"] for u in units}))[:300],
        "split": "train",
        "questions": qs,
        "n_tok": None,
        "needles": [u["id"] for u in units],
        "target_tok": target_tok,
    }


def load_filler(split):
    out = {fam: list(jl_iter(os.path.join(FILLER, f"{fam}_{split}.jsonl"))) for fam in FAMILIES}
    if split == "train":
        out["wiki"] += list(jl_iter(os.path.join(FILLER, "wiki_train1.jsonl")))
    return out


def build_test_haystacks(seed=1):
    """Writes test/haystack_grid.jsonl (5 lengths x 5 depths x 40 documents, one needle each) and
    test/haystack_64k.jsonl (~100 documents of ~63k tokens, three needles each) from test-split passages and test filler.
    The 64k documents exceed MAX_TOKENS on purpose and are only token counted."""
    rng = random.Random(seed)
    tdir = os.path.join(ASSEMBLED, "test")
    test = {}
    for n in TEST_NEEDLE_SOURCES:
        p = os.path.join(tdir, n + ".jsonl")
        if os.path.exists(p):
            test[n] = [r for r in jl_iter(p) if r["n_tok"] <= 900 and 1 <= len(r["questions"]) <= 8]
    banned = {r["group"][5:] for v in test.values() for r in v if r["group"].startswith("wiki:")}
    streams = {f: Stream(v, banned) for f, v in load_filler("test").items()}
    units = [r for v in test.values() for r in v]
    rng.shuffle(units)
    units = [u for u in units if any(q["spans"] for q in u["questions"])]
    st = collections.Counter()
    grid = []
    ui = 0
    for b in (2048, 4096, 8192, 16384, 31500):
        for d in (0.05, 0.25, 0.5, 0.75, 0.95):
            for k in range(40):
                fam = FAMILIES[(k + int(d * 20)) % 3]
                doc = None
                for _ in range(6):  # a needle whose questions all clash with the filler is replaced by the next one
                    u = units[ui]
                    ui += 1
                    if streams[fam].left() < b * 1.3:
                        fam = max(FAMILIES, key=lambda f: streams[f].left())
                    doc = build_hay([u], streams[fam], b, [d], rng, st, name=f"grid{b}_{d}")
                    if doc is not None:
                        break
                    st["grid_retry"] += 1
                if doc is None:
                    st["grid_failed"] += 1
                    continue
                doc.update(fam=fam, bucket=b, depth=d, group="hay:" + u["group"], src="haystack_grid")
                doc.pop("needles", None)
                grid.append(doc)
    g, s1 = tokenise_records(grid)
    jl_write(os.path.join(tdir, "haystack_grid.jsonl"), g)
    logger.info("grid %d %s %s", len(g), dict(st), dict(s1))
    big = []
    for k in range(100):
        us = [units[ui + j] for j in range(3)]
        ui += 3
        fam = FAMILIES[k % 3]
        if streams[fam].left() < 63000 * 1.3:
            fam = max(FAMILIES, key=lambda f: streams[f].left())
        doc = build_hay(us, streams[fam], 63000, [rng.random() for _ in us], rng, st, name="hay64k")
        if doc is None:
            st["64k_failed"] += 1
            continue
        doc.update(fam=fam, bucket=65536, src="haystack_64k")
        doc.pop("needles", None)
        doc["n_tok"] = len(tokenizer()(doc["doc"], add_special_tokens=False)["input_ids"])
        big.append(doc)
    jl_write(os.path.join(tdir, "haystack_64k.jsonl"), big)
    logger.info("64k %d %s", len(big), dict(st))
