"""Collects the raw material and assembles the first train, dev, cal and test files. It loads every source into a
pool, cuts filler passages, removes documents that share a group or hash with a test set, merges identical documents,
and adds haystack, evidence-removed and cross-document negative documents."""

import bisect
import collections
import hashlib
import json
import logging
import os
import random
import re
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import pyarrow.parquet as pq
import sources
from common import (
    ASSEMBLED,
    FILLER,
    POOLS,
    doc_hash,
    full_hash,
    jl_iter,
    jl_write,
    tokenise_batch,
    tokenise_records,
    tokenizer,
    uniform_hash,
)
from huggingface_hub import HfApi, hf_hub_download

logger = logging.getLogger(__name__)


# Source pools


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


# Filler passages


def _download(repo, filename):
    return hf_hub_download(repo, filename, repo_type="dataset", token=False)


def _ntok_chunk(texts):
    return [len(x) for x in tokenizer()(texts, add_special_tokens=False)["input_ids"]]


def _ntoks(texts, workers=12, chunk=64):
    chunks = [texts[i : i + chunk] for i in range(0, len(texts), chunk)]
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_ntok_chunk, chunks))
    return [n for r in res for n in r]


def _cut_paras(text, max_chars):
    if len(text) <= max_chars:
        return text
    out = []
    n = 0
    for p in text.split("\n\n"):
        if n + len(p) > max_chars and out:
            break
        out.append(p)
        n += len(p) + 2
    return "\n\n".join(out)


def _write_filler(name, items):
    for x, n in zip(items, _ntoks([x["text"] for x in items]), strict=False):
        x["n_tok"] = n
    items = [x for x in items if x["n_tok"] >= 150]
    jl_write(os.path.join(FILLER, name + ".jsonl"), items)
    logger.info("FILLER %s %d items %.2f M tokens", name, len(items), sum(x["n_tok"] for x in items) / 1e6)


def build_filler():
    """Wikipedia 20231101.en (shard 0 and a band of shard 1 for train, another band of shard 1 for test), PG19 books
    (train shard 0, official test split; unwrapped and cut at paragraphs into ~12k-character pieces) and FineWeb-Edu
    sample-10BT shard 0 (hash bands for train and test). Each passage is consumed once by the haystack builders."""

    def done(n):
        return os.path.exists(os.path.join(FILLER, n + ".jsonl"))

    for name, shard, lo, p in (
        ("wiki_train", 0, 0.0, 0.95),
        ("wiki_train1", 1, 0.20, 0.95),
        ("wiki_test", 1, 0.0, 0.12),
    ):
        if done(name):
            continue
        f = _download("wikimedia/wikipedia", f"20231101.en/train-0000{shard}-of-00041.parquet")
        items = []
        for b in pq.ParquetFile(f).iter_batches(batch_size=2000, columns=["id", "title", "text"]):
            for r in b.to_pylist():
                if lo <= uniform_hash("w" + r["id"]) < p and len(r["text"]) >= 1500:
                    items.append(
                        {"fam": "wiki", "key": r["id"], "title": r["title"], "text": _cut_paras(r["text"], 24000)}
                    )
        _write_filler(name, items)
    if not (done("pg19_train") and done("pg19_test")):
        pg19 = sorted(
            s.rfilename
            for s in HfApi().dataset_info("emozilla/pg19", token=False).siblings
            if s.rfilename.startswith("data/") and s.rfilename.endswith(".parquet")
        )
        pg19_files = {
            "train": [p for p in pg19 if "train-00000" in p][0],
            "test": [p for p in pg19 if "test" in p][0],
        }
    for name, fsel, p in (("pg19_train", "train", 0.80), ("pg19_test", "test", 1.0)):
        if done(name):
            continue
        f = _download("emozilla/pg19", pg19_files[fsel])
        items = []
        for b in pq.ParquetFile(f).iter_batches(batch_size=50, columns=["short_book_title", "url", "text"]):
            for r in b.to_pylist():
                if uniform_hash("p" + r["url"]) >= p:
                    continue
                paras = [re.sub(r"\s*\n\s*", " ", x).strip() for x in re.split(r"\n\s*\n", r["text"])]
                paras = [x for x in paras if x]
                cur, n, k = [], 0, 0
                for x in paras:
                    cur.append(x)
                    n += len(x)
                    if n >= 12000:
                        items.append(
                            {
                                "fam": "pg19",
                                "key": f"{r['url']}#{k}",
                                "title": r["short_book_title"],
                                "text": "\n\n".join(cur),
                            }
                        )
                        cur, n, k = [], 0, k + 1
        _write_filler(name, items)
    if not (done("web_train") and done("web_test")):
        f = _download("HuggingFaceFW/fineweb-edu", "sample/10BT/000_00000.parquet")
        tr, te = [], []
        for b in pq.ParquetFile(f).iter_batches(batch_size=4000, columns=["id", "text", "token_count", "url"]):
            for r in b.to_pylist():
                u = uniform_hash("f" + r["id"])
                if 250 <= r["token_count"] <= 9000:
                    it = {"fam": "web", "key": r["id"], "title": r["url"], "text": _cut_paras(r["text"], 30000)}
                    if u < 0.14:
                        tr.append(it)
                    elif u > 0.992:
                        te.append(it)
        _write_filler("web_train", tr)
        _write_filler("web_test", te)


# Haystack documents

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
            if sp and sources.ambiguous(doc, sp):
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


# Assembly

TRAIN_EXCLUDE = {"pile_ner"}  # kept out of the assembled train; clean.py adds a capped slice later
NEEDLE_SRC = [
    "squad2",
    "adversarial_qa",
    "tydi_goldp",
    "quoref",
    "drop",
    "duorc",
    "multispanqa",
    "mrqa_newsqa",
    "mrqa_nq",
    "mrqa_hotpot",
    "mrqa_triviaqa",
    "mrqa_searchqa",
    "subjqa",
    "ropes",
    "clapnq",
    "musique",
    "covid_qa",
]
EVRM_SRC = ["squad2", "adversarial_qa", "tydi_goldp", "mrqa_newsqa", "mrqa_nq", "ropes"]
NEG_HAY_SRC = (
    "squad2",
    "adversarial_qa",
    "mrqa_nq",
    "mrqa_newsqa",
    "tydi_goldp",
    "ropes",
    "mrqa_hotpot",
    "duorc",
    "quoref",
)
HAY_FRAC = 0.20  # share of eligible short units reserved, as a disjoint slice, for haystack needles
EVRM_FRAC = 0.06
ZERO_FRAC = 0.27  # target share of zero-span questions in train; cross-document negatives fill the gap
BUCKETS = [(2048, 0.10), (4096, 0.22), (8192, 0.26), (16384, 0.24), (31500, 0.18)]
BUCKET_Q = {2048: (1, 6), 4096: (2, 8), 8192: (3, 10), 16384: (4, 12), 31500: (6, 12)}
FAM_W = [("wiki", 0.5), ("pg19", 0.2), ("web", 0.3)]


def load_pools(names):
    out = {}
    for n in names:
        p = os.path.join(POOLS, n, "pool.jsonl")
        if os.path.exists(p):
            out[n] = list(jl_iter(p))
        else:
            logger.warning("MISSING POOL %s", n)
    return out


def remap_spans(src_doc, dst_doc, spans):
    """Maps char spans between documents equal up to whitespace by counting non-space characters; None if impossible."""
    ia = [i for i, c in enumerate(dst_doc) if not c.isspace()]
    ib = [i for i, c in enumerate(src_doc) if not c.isspace()]
    if len(ia) != len(ib):
        return None
    pos = {j: k for k, j in enumerate(ib)}
    out = []
    for a, b in spans:
        ka = next((pos[j] for j in range(a, b) if j in pos), None)
        kb = next((pos[j] for j in range(b - 1, a - 1, -1) if j in pos), None)
        if ka is None or kb is None:
            return None
        out.append([ia[ka], ia[kb] + 1])
    return out


def merge_identical(recs, stats):
    """One record per distinct normalised document: the questions of identical documents from several sources are
    unioned (deduped by text, spans of a whitespace variant remapped), keeping each question's own ``src``."""
    by = collections.OrderedDict()
    for r in recs:
        by.setdefault(full_hash(r["doc"]), []).append(r)
    out = []
    for rs in by.values():
        if len(rs) == 1:
            out.append(rs[0])
            continue
        rs.sort(key=lambda r: sources.SOURCE_ORDER.index(r["src"]) if r["src"] in sources.SOURCE_ORDER else 99)
        base = dict(rs[0])
        qs = []
        seen = set()
        for r in rs:
            for q in r["questions"]:
                if q["text"] in seen:
                    stats["merge_dup_question"] += 1
                    continue
                if r["doc"] == base["doc"]:
                    sp = q["spans"]
                else:
                    sp = remap_spans(r["doc"], base["doc"], q["spans"])
                    stats["merge_remapped_whitespace_variant"] += 1
                    if sp is None or any(not base["doc"][a:b].strip() for a, b in sp):
                        stats["merge_remap_failed_dropped"] += 1
                        continue
                seen.add(q["text"])
                qq = dict(q, spans=sp)
                qq["src"] = question_src(r, q)
                qs.append(qq)
        stats["merged_docs"] += 1
        stats["merged_extra_docs_removed"] += len(rs) - 1
        base["questions"] = qs
        out.append(base)
    return out


def sentence_ranges(doc):
    pos, out = 0, []
    for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", doc):
        out.append((pos, m.start()))
        pos = m.end()
    out.append((pos, len(doc)))
    return out


def build_evidence_removed(r, rng):
    """Deletes the sentences holding the gold span of one single-span question, which becomes zero-span; other questions
    whose spans miss the deleted range keep their labels. None if impossible."""
    doc = r["doc"]
    cand = [q for q in r["questions"] if len(q["spans"]) == 1]
    if not cand:
        return None
    q = rng.choice(cand)
    ((a, b),) = q["spans"]
    ans = doc[a:b].lower()
    sents = sentence_ranges(doc)
    if len(sents) < 4:
        return None
    hit = [(s, e) for s, e in sents if s < b and a < e]
    if not hit:
        return None
    ra, rb = hit[0][0], hit[-1][1]
    while rb < len(doc) and doc[rb].isspace():
        rb += 1
    new = doc[:ra] + doc[rb:]
    if len(new) < 300 or ans in new.lower():
        return None
    shift = rb - ra
    qs = []
    for o in r["questions"]:
        if o is q:
            qs.append(
                {
                    "text": q["text"],
                    "spans": [],
                    "answerable": False,
                    "derived": "evidence_removed",
                    "donor_answers": [doc[a:b]],
                }
            )
            continue
        if any(s < rb and ra < e for s, e in o["spans"]):
            continue
        sp = [[s - shift if s >= rb else s, e - shift if s >= rb else e] for s, e in o["spans"]]
        if all(new[s:e] == doc[s2:e2] for (s, e), (s2, e2) in zip(sp, o["spans"], strict=False)):
            qs.append(dict(o, spans=sp))
    return {**r, "id": "evrm:" + r["id"], "doc": new, "questions": qs, "n_tok": None, "derived": "evidence_removed"}


def _decontaminate(pools, test):
    """Train and dev records whose group or document hash occurs in any test set, and train records sharing one with
    dev, are removed."""
    tg, th, tf = set(), set(), set()
    for v in test.values():
        for r in v:
            tg.add(r["group"])
            th.add(doc_hash(r["doc"]))
            tf.add(full_hash(r["doc"]))
    train, dev = [], []
    leak = collections.Counter()
    for n, v in pools.items():
        if n in TRAIN_EXCLUDE or n in sources.TEST_ONLY:
            continue
        for r in v:
            if r["split"] == "test":
                continue
            if r["group"] in tg or doc_hash(r["doc"]) in th or full_hash(r["doc"]) in tf:
                leak[f"{n}.{r['split']}"] += len(r["questions"])
                continue
            (train if r["split"] == "train" else dev).append(r)
    dg = {r["group"] for r in dev}
    dh = {doc_hash(r["doc"]) for r in dev}
    keep = []
    for r in train:
        if r["group"] in dg or doc_hash(r["doc"]) in dh:
            leak[f"{r['src']}.train_vs_dev"] += len(r["questions"])
        else:
            keep.append(r)
    logger.info("decontam %s", dict(leak))
    return keep, dev


def _build_train_haystacks(needles, short, streams, rng):
    neg_pool = [(r, q) for r in short for q in r["questions"] if q["spans"] and r["src"] in NEG_HAY_SRC]
    rng.shuffle(needles)
    hay = []
    hs = collections.Counter()
    i = 0
    fams = [f for f, _ in FAM_W]
    fw = [w for _, w in FAM_W]
    lengths = [x for x, _ in BUCKETS]
    while i < len(needles):
        b = rng.choices(lengths, weights=[w for _, w in BUCKETS])[0]
        lo, hi = BUCKET_Q[b]
        want = rng.randint(lo, hi)
        units = []
        nq = 0
        ntk = 0
        while (
            i < len(needles)
            and (nq == 0 or (nq + len(needles[i]["questions"]) <= hi and ntk + needles[i]["n_tok"] <= 0.45 * b))
            and nq < want
        ):
            units.append(needles[i])
            nq += len(needles[i]["questions"])
            ntk += needles[i]["n_tok"]
            i += 1
        while ntk > 0.6 * b and b < BUCKETS[-1][0]:  # needles too long for this length: take the next one
            b = lengths[lengths.index(b) + 1]
        avail = [f for f in fams if streams[f].left() > b * 1.2]
        if not avail:
            hs["stopped_filler_exhausted_units_left"] = len(needles) - i + len(units)
            i -= len(units)
            break
        fam = rng.choices(avail, weights=[fw[fams.index(f)] for f in avail])[0]
        depths = [rng.random() for _ in units]
        d = build_hay(
            units, streams[fam], b, depths, rng, hs, neg_pool, n_neg=rng.choice([0, 0, 1, 1, 2]), name=f"hay{b}{fam}"
        )
        if d is None:
            hs["hay_failed"] += 1
            continue
        d["fam"] = fam
        d["bucket"] = b
        hay.append(d)
    leftover = needles[i:]
    logger.info("haystack docs %d leftover units %d %s", len(hay), len(leftover), dict(hs))
    return hay, leftover


def _add_cross_doc_negatives(short, evrm, hay, rng):
    """Attaches to short documents donor questions whose answers they lack, as new zero-span (doc, question) pairs,
    until zero-span questions reach ZERO_FRAC of train."""

    def nz(rs):
        return sum(1 for r in rs for q in r["questions"] if not q["spans"])

    def nq_(rs):
        return sum(len(r["questions"]) for r in rs)

    r0 = nq_(short) + nq_(evrm) + nq_(hay)
    z0 = nz(short) + nz(evrm) + nz(hay)
    n_cross = int(max(0, (ZERO_FRAC * r0 - z0) / (1 - ZERO_FRAC)))
    n_cross = min(n_cross, int(0.35 * len(short)))
    donors_by_src = collections.defaultdict(list)
    for r in short:
        for q in r["questions"]:
            if q["spans"] and len(q["text"].split()) >= 4:
                donors_by_src[r["src"]].append((r, q))
    allrows = [(r, q) for v in donors_by_src.values() for (r, q) in v]
    cand = [r for r in short if r["n_tok"] <= 3000 and r["src"] not in ("cuad", "contract_nli", "qasper", "covid_qa")]
    rng.shuffle(cand)
    added = 0
    for target in cand:
        if added >= n_cross:
            break
        pool = donors_by_src.get(target["src"]) if rng.random() < 0.7 and donors_by_src.get(target["src"]) else allrows
        low = target["doc"].lower()
        for _ in range(12):
            dr, q = pool[rng.randrange(len(pool))]
            if dr["group"] == target["group"] or any(q["text"] == x["text"] for x in target["questions"]):
                continue
            ans = [dr["doc"][a:b].lower() for a, b in q["spans"]]
            if any(len(x) < 2 or x in low for x in ans):
                continue
            target["questions"].append(
                {
                    "text": q["text"],
                    "spans": [],
                    "answerable": False,
                    "src": question_src(dr, q),
                    "derived": "xdoc_neg",
                    "donor_answers": [dr["doc"][a:b] for a, b in q["spans"]][:4],
                }
            )
            added += 1
            break
    logger.info("xdoc target %d added %d candidate docs %d", n_cross, added, len(cand))


def assemble(seed=0):
    rng = random.Random(seed)
    t0 = time.time()
    pools = load_pools([n for n in sources.SOURCE_ORDER if os.path.exists(os.path.join(POOLS, n, "pool.jsonl"))])
    logger.info("loaded pools %s", {n: len(v) for n, v in pools.items()})
    test = {n: [r for r in v if r["split"] == "test"] for n, v in pools.items()}
    train, dev = _decontaminate(pools, test)
    ms = collections.Counter()
    train = merge_identical(train, ms)
    dev = merge_identical(dev, ms)
    logger.info("merge %s", dict(ms))
    needles, evrm_src, short = [], [], []
    for r in train:
        u = uniform_hash(full_hash(r["doc"]) + "needle")
        if r["src"] in NEEDLE_SRC and r["n_tok"] <= 2500 and 1 <= len(r["questions"]) <= 12 and u < HAY_FRAC:
            needles.append(r)
        elif r["src"] in EVRM_SRC and r["n_tok"] <= 700 and uniform_hash(full_hash(r["doc"]) + "evrm") < EVRM_FRAC:
            evrm_src.append(r)
        else:
            short.append(r)
    logger.info("slices needles %d evidence-removed %d short %d", len(needles), len(evrm_src), len(short))
    evrm = []
    for r in evrm_src:
        e = build_evidence_removed(r, rng)
        if e is None:
            short.append(r)
        else:
            evrm.append(e)
    banned = {r["group"][5:] for r in train + dev + sum(test.values(), []) if r["group"].startswith("wiki:")}
    streams = {f: Stream(v, banned) for f, v in load_filler("train").items()}
    hay, leftover = _build_train_haystacks(needles, short, streams, rng)
    short += leftover  # needle units the filler could not hold go back to the short documents
    _add_cross_doc_negatives(short, evrm, hay, rng)
    new, tst = tokenise_records(hay + evrm)
    logger.info("tokenised new docs, drops %s", dict(tst))
    seen = set()
    fin = []
    for r in short + new:
        h = full_hash(r["doc"])
        qs = []
        for q in r["questions"]:
            k = (h, q["text"])
            if k in seen:
                continue
            seen.add(k)
            qs.append(q)
        if qs:
            fin.append({**r, "questions": qs})
    rng.shuffle(fin)
    dev = [r for r in dev if r["src"] not in TRAIN_EXCLUDE]
    rng.shuffle(dev)
    cal, dev = dev[:300], dev[300:]
    for name, recs in (("train", fin), ("dev", dev), ("cal", cal)):
        for r in recs:
            r.pop("split", None)
            if name != "train":
                r.pop("needles", None)
        logger.info("WROTE %s %d docs", name, jl_write(os.path.join(ASSEMBLED, name + ".jsonl"), recs))
    tdir = os.path.join(ASSEMBLED, "test")
    os.makedirs(tdir, exist_ok=True)
    for n, v in test.items():
        if n in TRAIN_EXCLUDE:
            continue
        jl_write(os.path.join(tdir, n + ".jsonl"), [{k: x for k, x in r.items() if k != "split"} for r in v])
    logger.info("assemble done %d s", round(time.time() - t0))


def collect():
    build_pools()
    build_filler()
    assemble()
    build_test_haystacks()
