"""Assembly of the pools into train, dev, cal and per-source test files under work/assembled: decontamination against
every test set, merging of identical documents, train haystacks, evidence-removed documents and cross-document
negatives, then a final (document, question) dedupe."""

import collections
import logging
import os
import random
import re
import time

import sources
from haystacks import Stream, build_hay, load_filler, question_src
from records import ASSEMBLED, POOLS, doc_hash, full_hash, jl_iter, jl_write, tokenise_records, uniform_hash

logger = logging.getLogger(__name__)

TRAIN_EXCLUDE = {"pile_ner"}  # kept out of the assembled train; pile_ner_topup.py adds a capped slice later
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
