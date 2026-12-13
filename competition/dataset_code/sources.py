"""Source registry and per-source adapters of GemmaSpan-data, plus the label hygiene and split rules they share.

Every adapter yields records {id, src, doc, group, split_hint, questions: [{text, spans, answerable}]}, where ``group``
is the unit that never straddles splits and ``split_hint`` is the source's own split: "train" or "val" (the held-out
test set). ``adapter_drops`` counts the answers an adapter could not label.
"""

import collections
import dataclasses
import json
import os
import random
import re
import zipfile
from collections.abc import Callable

import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from records import RAW, doc_hash, uniform_hash

CONV = "refs/convert/parquet"
MARK = re.compile(r"\[(?:TLE|DOC|PAR)\]")
LIST_Q = [
    "List every {t} mentioned in the text.",
    "Which parts of the text name a {t}?",
    "Highlight all {t} mentions.",
    "What are the {t}s in this passage?",
]
# Source priority: the order pools are built in and the source a merged duplicate document keeps.
SOURCE_ORDER = [
    "mrqa_searchqa",
    "mrqa_nq",
    "mrqa_hotpot",
    "mrqa_triviaqa",
    "mrqa_newsqa",
    "squad2",
    "duorc",
    "drop",
    "pile_ner",
    "musique",
    "adversarial_qa",
    "quoref",
    "subjqa",
    "cuad",
    "qasper",
    "contract_nli",
    "multispanqa",
    "clapnq",
    "tydi_goldp",
    "ropes",
    "covid_qa",
    "conll_ner",
    "ontonotes_ner",
    "faitheval",
    "ood_bioasq",
    "ood_drop",
    "ood_duorc",
    "ood_race",
    "ood_relext",
    "ood_textbookqa",
]

adapter_drops = collections.Counter()


@dataclasses.dataclass
class Source:
    name: str
    load: Callable  # (limit: int | None) -> iterator of records
    licence: str
    official_val: bool = False  # the source's own validation split is its held-out test set
    p_test: float = 0.03  # group fraction carved into test when there is no official split
    p_dev: float = 0.02
    strict_occ: bool = True  # drop questions whose answer text also occurs unlabelled elsewhere in the doc


def mkrec(src, id_, doc, qs, group=None, split_hint="train", **extra):
    qs = [
        {**q, "text": q["text"].strip(), "spans": [list(s) for s in q["spans"]], "answerable": bool(q["spans"])}
        for q in qs
    ]
    return dict(
        id=f"{src}:{id_}", src=src, doc=doc, group=group or doc_hash(doc), split_hint=split_hint, questions=qs, **extra
    )


def ambiguous(doc, spans, min_len=4):
    """True if a labelled answer text also occurs elsewhere in the doc without a label (it would teach false negatives)."""
    c = collections.Counter(doc[a:b] for a, b in spans)
    return any(len(t) >= min_len and doc.count(t) != n for t, n in c.items())


def split_of(rec, spec):
    u = uniform_hash(rec["group"])
    if spec.official_val:
        return "test" if rec["split_hint"] == "val" else ("dev" if u < spec.p_dev else "train")
    return "test" if u < spec.p_test else ("dev" if u < spec.p_test + spec.p_dev else "train")


def strip_markers(ctx):
    """Replaces each MRQA [TLE]/[DOC]/[PAR] marker by one newline; returns (new_ctx, mapping old position -> new)."""
    parts, mapping, n, pos = [], [], 0, 0
    for m in MARK.finditer(ctx):
        seg = ctx[pos : m.start()]
        mapping += list(range(n, n + len(seg)))
        parts.append(seg)
        n += len(seg)
        mapping += [n] * (m.end() - m.start())
        parts.append("\n")
        n += 1
        pos = m.end()
    seg = ctx[pos:]
    mapping += list(range(n, n + len(seg)))
    parts.append(seg)
    n += len(seg)
    mapping.append(n)
    return "".join(parts), mapping


def hf(repo, fname, rev=None):
    return hf_hub_download(repo, fname, repo_type="dataset", revision=rev, token=False)


def hf_json(repo, fname):
    with open(hf(repo, fname), encoding="utf-8") as f:
        return json.load(f)


def hf_lines(repo, fname):
    with open(hf(repo, fname), encoding="utf-8") as f:
        return f.readlines()


def parquet_rows(repo, fname, rev=None, columns=None, batch=4000):
    pf = pq.ParquetFile(hf(repo, fname, rev))
    for b in pf.iter_batches(batch_size=batch, columns=columns):
        yield from b.to_pylist()


def as_list(x):
    return list(x) if x is not None else []


def locate_all(doc, s):
    out, i = [], doc.find(s)
    while i >= 0:
        out.append((i, i + len(s)))
        i = doc.find(s, i + 1)
    return out


def locate_ci(doc, s):
    """exact occurrences first; if none, case-insensitive ones (spans always index the doc's own text)"""
    occ = locate_all(doc, s)
    if occ or not s.strip():
        return occ
    return [m.span() for m in re.finditer(re.escape(s), doc, re.I)]


def merge_adjacent(doc, spans):
    spans = sorted(set(map(tuple, spans)))
    out = []
    for a, b in spans:
        if out and not doc[out[-1][1] : a].strip():
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return [list(x) for x in out]


# SQuAD-like wiki sets with char offsets
def squad2(limit=None):
    for split, hint in (("train", "train"), ("validation", "val")):
        by = {}
        for r in load_dataset("rajpurkar/squad_v2", split=split, token=False):
            by.setdefault((r["title"], r["context"]), []).append(r)
        for i, ((title, ctx), rows) in enumerate(by.items()):
            if limit and i >= limit:
                break
            qs = []
            for r in rows:
                a = r["answers"]
                qs.append(
                    {
                        "text": r["question"],
                        "spans": [[a["answer_start"][0], a["answer_start"][0] + len(a["text"][0])]]
                        if a["text"]
                        else [],
                    }
                )
            yield mkrec("squad2", f"{split}{i}", ctx, qs, group="wiki:" + title, split_hint=hint)


def _sq_rows(
    repo, files, name, hints, title_key="title", limit=None, extra_filter=None, group_prefix="wiki:", rev=None
):
    for fn, hint in zip(files, hints, strict=False):
        by = {}
        for r in parquet_rows(repo, fn, rev):
            if extra_filter and not extra_filter(r):
                continue
            by.setdefault((r.get(title_key) or "", r["context"]), []).append(r)
        for i, ((t, ctx), rows) in enumerate(by.items()):
            if limit and i >= limit:
                break
            qs = []
            for r in rows:
                a = r["answers"]
                txt, st = as_list(a["text"]), as_list(a["answer_start"])
                qs.append({"text": r["question"], "spans": [[st[0], st[0] + len(txt[0])]] if txt else []})
            yield mkrec(name, f"{hint}{i}", ctx, qs, group=(group_prefix + t) if t else None, split_hint=hint)


def adversarial_qa(limit=None):
    base = "adversarialQA/"
    # The official test split of AdversarialQA is unlabelled; its empty answers would read as zero-span labels.
    yield from _sq_rows(
        "UCLNLP/adversarial_qa",
        [base + "train-00000-of-00001.parquet", base + "validation-00000-of-00001.parquet"],
        "adversarial_qa",
        ["train", "val"],
        limit=limit,
    )


def tydi_goldp(limit=None):
    yield from _sq_rows(
        "google-research-datasets/tydiqa",
        ["secondary_task/train/0000.parquet", "secondary_task/validation/0000.parquet"],
        "tydi_goldp",
        ["train", "val"],
        limit=limit,
        extra_filter=lambda r: r["id"].startswith("english"),
        rev=CONV,
    )


def quoref(limit=None):
    """nc33/multispan_quoref: Quoref re-labelled with ALL answer spans (answers.answer_start / answers.text)."""
    for fn, hint in (
        ("data/train-00000-of-00001-658ddd7a6bdf148e.parquet", "train"),
        ("data/validation-00000-of-00001-b6504a7f0695a76a.parquet", "val"),
    ):
        by = {}
        for r in parquet_rows("nc33/multispan_quoref", fn, columns=["id", "question", "context", "answers"]):
            by.setdefault(r["context"], []).append(r)
        for i, (ctx, rows) in enumerate(by.items()):
            if limit and i >= limit:
                break
            qs = []
            for r in rows:
                a = r["answers"]
                sp = sorted(
                    {
                        (s, s + len(t))
                        for s, t in zip(as_list(a["answer_start"]), as_list(a["text"]), strict=False)
                        if ctx[s : s + len(t)] == t
                    }
                )
                if sp:
                    qs.append({"text": r["question"], "spans": sp})
            if qs:
                yield mkrec("quoref", f"{hint}{i}", ctx, qs, split_hint=hint)


def _words_to_text(words, labels):
    text, offs = "", []
    for w in words:
        offs.append((len(text), len(text) + len(w)))
        text += w + " "
    sp, cur = [], None
    for (a, b), label in zip(offs, labels, strict=False):
        if label == "B":
            cur = [a, b]
            sp.append(cur)
        elif label == "I" and cur:
            cur[1] = b
        else:
            cur = None
    return text.rstrip(), sp


def multispanqa(limit=None):
    """nc33/multiSpanQa_exp = MultiSpanQA 'expanded' (2+-span basic set + single-span + unanswerable questions); word-level BIO -> char spans."""
    for fn, hint in (("MultiSpanQA_expand_data/train.json", "train"), ("MultiSpanQA_expand_data/valid.json", "val")):
        d = hf_json("nc33/multiSpanQa_exp", fn)["data"]
        by = {}
        for r in d:
            text, sp = _words_to_text(r["context"], r["label"])
            by.setdefault(text, []).append((r, sp))
        for i, (text, rows) in enumerate(by.items()):
            if limit and i >= limit:
                break
            qs = [{"text": " ".join(r["question"]) + "?", "spans": sp} for r, sp in rows]
            yield mkrec("multispanqa", f"{hint}{i}", text, qs, split_hint=hint)


# MRQA (NewsQA, HotpotQA, NQ, TriviaQA-web, SearchQA) + OOD test-only subsets
MRQA_SUBSETS = {
    "NewsQA": "mrqa_newsqa",
    "HotpotQA": "mrqa_hotpot",
    "NaturalQuestionsShort": "mrqa_nq",
    "TriviaQA-web": "mrqa_triviaqa",
    "SearchQA": "mrqa_searchqa",
}
MRQA_OOD = {
    "BioASQ": "ood_bioasq",
    "DROP": "ood_drop",
    "DuoRC.ParaphraseRC": "ood_duorc",
    "RACE": "ood_race",
    "RelationExtraction": "ood_relext",
    "TextbookQA": "ood_textbookqa",
}
MRQA_COLS = ["subset", "context", "qid", "question", "detected_answers"]
MRQA_FILES = {
    "train": [f"plain_text/train-0000{i}-of-00009.parquet" for i in range(9)],
    "val": ["plain_text/validation-00000-of-00001.parquet"],
    "ood": ["plain_text/test-00000-of-00001.parquet"],
}


def _mrqa_rows(subset, parts, limit=None):
    for part in parts:
        for fn in MRQA_FILES[part]:
            for r in parquet_rows("mrqa-workshop/mrqa", fn, columns=MRQA_COLS):
                if r["subset"] == subset:
                    yield part, r


def _norm(x):
    return re.sub(r"[\W_]+", "", x.lower())


def _strip_art(x):
    return re.sub(r"^(the|a|an)\s+", "", x.strip(), flags=re.I)


def mrqa(subset, name, parts=("train", "val"), limit=None, all_occ=False, max_occ=12):
    """MRQA flat rows. detected_answers.char_spans[k].{start,end}[j] (end INCLUSIVE); MRQA span detection is token-based, so a span is accepted only
    if its normalised text equals the (article-stripped) answer text. One span per question = first detected occurrence of the first answer; with
    all_occ=True (TriviaQA / SearchQA, distant supervision) ALL word-bounded case-insensitive occurrences of that answer string in the doc are
    labelled (questions with > max_occ occurrences are dropped as too generic). The label-hygiene pass (sources.hygiene) then drops questions
    whose answer string also occurs unlabelled."""
    hint = {"train": "train", "val": "val", "ood": "val"}
    for part in parts:
        by = {}
        for _, r in _mrqa_rows(subset, [part]):
            by.setdefault(r["context"], []).append(r)
            if limit and len(by) > limit:
                break
        for i, (ctx, rows) in enumerate(by.items()):
            if limit and i >= limit:
                break
            new, f = strip_markers(ctx)
            qs = []
            for r in rows:
                da = r["detected_answers"]
                if not da or not da["char_spans"] or not da["text"]:
                    adapter_drops["a_no_detected_answer"] += 1
                    continue
                cs = da["char_spans"][0]
                st, en = as_list(cs["start"]), as_list(cs["end"])
                if not st:
                    adapter_drops["a_no_detected_answer"] += 1
                    continue
                t = da["text"][0]
                s, e = st[0], en[0]
                a, b = f[s], f[e] + 1
                if b > len(new) or a >= b:
                    adapter_drops["a_span_mismatch"] += 1
                    continue
                seg = new[a:b]
                if _norm(seg) not in (_norm(t), _norm(_strip_art(t))) or not _norm(seg):
                    adapter_drops["a_span_mismatch"] += 1
                    continue
                a += len(seg) - len(seg.lstrip())
                b -= len(seg) - len(seg.rstrip())
                seg = new[a:b]
                if seg.count("(") > seg.count(")") and b < len(new) and new[b] == ")":
                    b += 1
                if seg.count(")") > seg.count("(") and a > 0 and new[a - 1] == "(":
                    a -= 1
                seg = new[a:b]
                if all_occ:
                    sp = [list(m.span()) for m in re.finditer(r"(?<!\w)" + re.escape(seg) + r"(?!\w)", new, re.I)]
                    if not sp:
                        sp = [[a, b]]
                    if len(sp) > max_occ:
                        adapter_drops["a_too_many_occurrences"] += 1
                        continue
                else:
                    sp = [[a, b]]
                qs.append({"text": r["question"], "spans": sp})
            if qs:
                yield mkrec(name, f"{part}{i}", new, qs, split_hint=hint[part])


# DROP / DuoRC (answer strings located in the passage)
def drop(limit=None):
    """ucinlp/drop: keep questions whose answer is made of 'span' items only; every span string must occur in the passage (hygiene then drops
    non-unique ones). Multi-span answers (several strings) become multi-span questions."""
    for fn, hint in (
        ("data/train-00000-of-00001.parquet", "train"),
        ("data/validation-00000-of-00001.parquet", "val"),
    ):
        by = {}
        for r in parquet_rows("ucinlp/drop", fn):
            by.setdefault(r["passage"], []).append(r)
        for i, (ctx, rows) in enumerate(by.items()):
            if limit and i >= limit:
                break
            qs = []
            for r in rows:
                a = r["answers_spans"]
                sp_, ty = as_list(a["spans"]), as_list(a["types"])
                if not sp_ or any(t != "span" for t in ty):
                    adapter_drops["a_non_span_answer"] += 1
                    continue
                spans = []
                for s in sp_:
                    occ = locate_all(ctx, s)
                    if not occ:
                        spans = None
                        break
                    spans.append(occ[0])  # first occurrence; hygiene rejects it if the string is not unique
                if not spans:
                    adapter_drops["a_span_not_in_passage"] += 1
                if spans:
                    qs.append({"text": r["question"], "spans": sorted(set(spans))})
            if qs:
                yield mkrec("drop", f"{hint}{i}", ctx, qs, split_hint=hint)


def duorc(limit=None):
    """ibm-research/duorc SelfRC + ParaphraseRC. Plot = doc. answers = alternative strings (first one found verbatim is used); no_answer -> zero-span.
    Official validation -> TEST, official labelled test split -> train. Group = movie title (both RCs of a movie stay in one split)."""
    fm = {"train": ("train", "train"), "validation": ("val", "val"), "test": ("train", "train")}
    for cfg in ("SelfRC", "ParaphraseRC"):
        for sp, (hint, _) in fm.items():
            by = {}
            for r in parquet_rows("ibm-research/duorc", f"{cfg}/{sp}-00000-of-00001.parquet"):
                by.setdefault((r["title"], r["plot"]), []).append(r)
            for i, ((t, plot), rows) in enumerate(by.items()):
                if limit and i >= limit:
                    break
                qs = []
                for r in rows:
                    if r["no_answer"] in (True, "True", "true"):
                        qs.append({"text": r["question"], "spans": []})
                        continue
                    spans = None
                    for ans in as_list(r["answers"]):
                        if len(ans.strip()) >= 1:
                            occ = locate_ci(plot, ans.strip())
                            if occ:
                                spans = [list(occ[0])]
                                break
                    if spans:
                        qs.append({"text": r["question"], "spans": spans})
                    else:
                        adapter_drops["a_answer_not_found_in_plot"] += 1
                if qs:
                    yield mkrec("duorc", f"{cfg}{sp}{i}", plot, qs, group="movie:" + t, split_hint=hint)


# long-document sources
def cuad(limit=None):
    """CUAD (theatticusproject/cuad-qa, parquet conversion): one row per (contract, clause category); regrouped per contract; empty answers = absent clause."""
    for fns, hint in (
        (["default/train/0000.parquet", "default/train/0001.parquet", "default/train/0002.parquet"], "train"),
        (["default/test/0000.parquet"], "val"),
    ):
        by = {}
        for fn in fns:
            for r in parquet_rows("theatticusproject/cuad-qa", fn, CONV):
                by.setdefault((r["title"], r["context"]), []).append(r)
        for i, ((title, ctx), rows) in enumerate(by.items()):
            if limit and i >= limit:
                break
            agg = {}  # cuad-qa stores ONE ANSWER PER ROW (ids '..._0', '_1', ...): union per question text
            for r in rows:
                a = r["answers"]
                sp = agg.setdefault(r["question"], set())
                sp |= {
                    (s, s + len(t))
                    for s, t in zip(as_list(a["answer_start"]), as_list(a["text"]), strict=False)
                    if ctx[s : s + len(t)] == t
                }
            qs = []
            for qt, sp in agg.items():
                m = []
                for a, b in sorted(sp):
                    if m and a < m[-1][1]:
                        m[-1] = [m[-1][0], max(b, m[-1][1])]
                    else:
                        m.append([a, b])
                qs.append({"text": qt, "spans": m})
            yield mkrec("cuad", f"{hint}{i}", ctx, qs, group="contract:" + title, split_hint=hint)


def qasper(limit=None):
    """allenai/qasper (parquet conversion). Doc = title + abstract + sections. Question labelled: all annotators 'unanswerable' -> zero-span; else the
    first annotator with extractive_spans (every string must occur in the doc, hygiene drops non-unique ones). Free-form / yes-no only -> skipped."""
    for fn, hint in (
        ("qasper/train/0000.parquet", "train"),
        ("qasper/validation/0000.parquet", "val"),
        ("qasper/test/0000.parquet", "train"),
    ):
        for i, r in enumerate(
            parquet_rows("allenai/qasper", fn, CONV, columns=["id", "title", "abstract", "full_text", "qas"], batch=64)
        ):
            if limit and i >= limit:
                break
            parts = [(r["title"] or "").strip(), (r["abstract"] or "").strip()]
            ft = r["full_text"]
            for sec, paras in zip(as_list(ft["section_name"]), as_list(ft["paragraphs"]), strict=False):
                parts.append((sec or "").strip())
                parts += [p.strip() for p in as_list(paras) if p and p.strip()]
            doc = "\n\n".join(p for p in parts if p)
            qs = []
            qa = r["qas"]
            for q, ans in zip(as_list(qa["question"]), as_list(qa["answers"]), strict=False):
                al = as_list(ans["answer"])
                un = [bool(a["unanswerable"]) for a in al]
                if al and all(un):
                    qs.append({"text": q, "spans": []})
                    continue
                pick = next((a for a in al if not a["unanswerable"] and as_list(a["extractive_spans"])), None)
                if pick is None:
                    adapter_drops["a_free_form_or_yesno_only"] += 1
                    continue
                spans = []
                for s in as_list(pick["extractive_spans"]):
                    occ = locate_all(doc, s)
                    if not occ:
                        spans = None
                        break
                    spans.append(occ[0])
                if spans:
                    qs.append({"text": q, "spans": sorted(set(spans))})
            if qs:
                yield mkrec("qasper", f"{hint}{i}", doc, qs, group="paper:" + r["id"], split_hint=hint)


def contract_nli(limit=None):
    """ContractNLI original release (stanfordnlp.github.io/contract-nli, CC BY 4.0): doc = NDA; question = 'which parts support <hypothesis>';
    spans = evidence spans (consecutive span indices merged); NotMentioned -> zero-span."""
    z = zipfile.ZipFile(os.path.join(RAW, "contract_nli", "contract-nli.zip"))
    for fn, hint in (("train", "train"), ("dev", "val"), ("test", "train")):
        d = json.loads(z.read(f"contract-nli/{fn}.json"))
        lab = d["labels"]
        for i, doc in enumerate(d["documents"]):
            if limit and i >= limit:
                break
            text, sps = doc["text"], doc["spans"]
            qs = []
            for k, v in doc["annotation_sets"][0]["annotations"].items():
                idx = sorted(v["spans"])
                ranges = []
                for j in idx:
                    a, b = sps[j]
                    if ranges and ranges[-1][2] == j - 1:
                        ranges[-1][1] = b
                        ranges[-1][2] = j
                    else:
                        ranges.append([a, b, j])
                qs.append(
                    {
                        "text": "Which parts of the contract support this statement: " + lab[k]["hypothesis"],
                        "spans": [[a, b] for a, b, _ in ranges],
                    }
                )
            yield mkrec("contract_nli", f"{fn}{i}", text, qs, group="nda:" + doc["file_name"], split_hint=hint)


def subjqa(limit=None):
    """megagonlabs/subjqa (parquet conversion), 6 review domains; answers.text empty -> zero-span. Official validation -> TEST; labelled official test -> train."""
    for dom in ("books", "electronics", "grocery", "movies", "restaurants", "tripadvisor"):
        for sp, hint in (
            ("validation", "val"),
            ("test", "train"),
            ("train", "train"),
        ):  # validation first: SubjQA splits share (review, question) pairs -> held-out copy wins the dedupe
            by = {}
            for r in parquet_rows("megagonlabs/subjqa", f"{dom}/{sp}/0000.parquet", CONV):
                by.setdefault((r["title"], r["context"]), []).append(r)
            for i, ((t, ctx), rows) in enumerate(by.items()):
                if limit and i >= limit:
                    break
                qs = []
                for r in rows:
                    a = r["answers"]
                    txt, st = as_list(a["text"]), as_list(a["answer_start"])
                    qs.append({"text": r["question"], "spans": [[st[0], st[0] + len(txt[0])]] if txt else []})
                yield mkrec("subjqa", f"{dom}{sp}{i}", ctx, qs, group=f"subj:{dom}:{t}", split_hint=hint)


def musique(limit=None):
    """bdsaglam/musique full v1.0 (answerable + unanswerable variants; the unanswerable twin of a question has one supporting paragraph removed, so
    the same question text appears with a DIFFERENT document). Doc = 20 paragraphs. Answerable: answer string located (hygiene: unique);
    unanswerable: kept only if neither the answer nor an alias occurs anywhere in the doc."""
    for fn, hint in (("musique_full_v1.0_train.jsonl", "train"), ("musique_full_v1.0_dev.jsonl", "val")):
        for i, line in enumerate(hf_lines("bdsaglam/musique", fn)):
            if limit and i >= limit:
                break
            r = json.loads(line)
            doc = "\n\n".join(f"{p['title']}\n{p['paragraph_text']}" for p in r["paragraphs"])
            if r["answerable"]:
                occ = locate_all(doc, r["answer"])
                if not occ:
                    adapter_drops["a_answer_not_in_doc"] += 1
                    continue
                qs = [{"text": r["question"], "spans": [list(occ[0])]}]
            else:
                low = doc.lower()
                if any(x and x.lower() in low for x in [r["answer"]] + list(r.get("answer_aliases") or [])):
                    adapter_drops["a_unanswerable_but_answer_in_doc"] += 1
                    continue
                qs = [{"text": r["question"], "spans": []}]
            yield mkrec("musique", f"{hint}{i}", doc, qs, split_hint=hint)


def clapnq(limit=None):
    """PrimeQA/clapnq (NQ passages). Spans = the annotators' selected sentences (first annotator; adjacent sentences merged); unanswerable -> zero-span."""
    for fn, hint in (
        ("clapnq_train_answerable.jsonl", "train"),
        ("clapnq_train_unanswerable.jsonl", "train"),
        ("clapnq_dev_answerable.jsonl", "val"),
        ("clapnq_dev_unanswerable.jsonl", "val"),
    ):
        for i, line in enumerate(hf_lines("PrimeQA/clapnq", fn)):
            if limit and i >= limit:
                break
            r = json.loads(line)
            p = r["passages"][0]
            doc = p["text"].strip()
            sel = r["output"][0]["selected_sentences"]
            spans = []
            pos = 0
            ok = True
            for s in sel:
                j = doc.find(s.strip(), pos)
                if j < 0:
                    ok = False
                    break
                spans.append((j, j + len(s.strip())))
                pos = j + len(s.strip())
            if not ok:
                adapter_drops["a_sentence_not_found"] += 1
                continue
            if "unanswerable" in fn:
                spans = []
            elif not spans:
                continue
            yield mkrec(
                "clapnq",
                f"{fn[:-6]}{i}",
                doc,
                [{"text": r["input"], "spans": merge_adjacent(doc, spans)}],
                group="wiki:" + p["title"],
                split_hint=hint,
            )


# NER-derived entity-list questions
def pile_ner(limit=None):
    """Universal-NER/Pile-NER-type (CC BY-NC 4.0): question per entity type present: 'List every <type> mentioned in the text.', gold = ALL word-bounded
    occurrences of the listed mentions; the dataset's own empty-answer types (negatives it adds) become zero-span questions."""
    d = hf_json("Universal-NER/Pile-NER-type", "train.json")
    for i, r in enumerate(d):
        if limit and i >= limit:
            break
        c = r["conversations"]
        text = c[0]["value"]
        if text.startswith("Text:"):
            text = text[5:]
        text = text.strip()
        rng = random.Random(i)
        qs = []
        for qv, av in zip(c[2::2], c[3::2], strict=False):
            m = re.search(r"What describes (.+) in the text\?", qv["value"])
            if not m:
                continue
            try:
                ments = json.loads(av["value"])
            except Exception:
                continue
            t = m.group(1)
            spans = []
            for s in sorted({x for x in ments if isinstance(x, str) and len(x.strip()) >= 2}, key=len, reverse=True):
                for x in re.finditer(r"(?<!\w)" + re.escape(s.strip()) + r"(?!\w)", text):
                    a, b = x.span()
                    if not any(a < d_ and c_ < b for c_, d_ in spans):
                        spans.append((a, b))
            if spans or not ments:
                qs.append({"text": rng.choice(LIST_Q).format(t=t), "spans": sorted(spans)})
        if qs:
            yield mkrec("pile_ner", i, text, qs)


def ropes(limit=None):
    """allenai/ropes: doc = background + situation; answer string located in the doc (hygiene drops non-unique ones). Official validation -> TEST."""
    for fn, hint in (
        ("plain_text/train-00000-of-00001.parquet", "train"),
        ("plain_text/validation-00000-of-00001.parquet", "val"),
    ):
        for i, r in enumerate(parquet_rows("allenai/ropes", fn)):
            if limit and i >= limit:
                break
            doc = r["background"].strip() + "\n\n" + r["situation"].strip()
            spans = None
            for ans in as_list(r["answers"]["text"]):
                occ = locate_ci(doc, ans.strip())
                if occ:
                    spans = [list(occ[0])]
                    break
            if spans is None:
                adapter_drops["a_answer_not_in_doc"] += 1
                continue
            yield mkrec("ropes", f"{hint}{i}", doc, [{"text": r["question"], "spans": spans}], split_hint=hint)


def covid_qa(limit=None):
    """deepset/covid_qa_deepset (SQuAD format, CORD-19 passages; only a train split exists -> group-hash carve-out)."""
    by = {}
    for r in parquet_rows("deepset/covid_qa_deepset", "covid_qa_deepset/train-00000-of-00001.parquet"):
        by.setdefault(r["context"], []).append(r)
    for i, (ctx, rows) in enumerate(by.items()):
        if limit and i >= limit:
            break
        qs = []
        for r in rows:
            a = r["answers"]
            txt, st = as_list(a["text"]), as_list(a["answer_start"])
            if txt and ctx[st[0] : st[0] + len(txt[0])] == txt[0]:
                qs.append({"text": r["question"], "spans": [[st[0], st[0] + len(txt[0])]]})
        if qs:
            yield mkrec("covid_qa", i, ctx, qs)


def _tner_lists(src, repo, files, label_file, names, limit=None, chunk=6, n_absent=1):
    """tner-format NER (tokens + tag ids) -> list questions. Consecutive sentences are grouped into ~`chunk`-sentence passages; one question per entity type
    PRESENT ('List every <type> mentioned in the text.', gold = exactly the annotated mentions) + `n_absent` zero-span questions for types ABSENT from the
    passage (fully annotated corpora). Official validation -> TEST, labelled official test -> train."""
    lab = hf_json(repo, label_file)
    inv = {v: k for k, v in lab.items()}
    for fns, hint in files:
        rows = []
        for fn in fns:
            rows += [json.loads(line) for line in hf_lines(repo, fn)]
        for ci, i0 in enumerate(range(0, len(rows), chunk)):
            if limit and ci >= limit:
                break
            text = ""
            ments = collections.defaultdict(list)
            for r in rows[i0 : i0 + chunk]:
                offs = []
                for w in r["tokens"]:
                    offs.append((len(text), len(text) + len(w)))
                    text += w + " "
                cur = None
                for (a, b), t in zip(offs, r["tags"], strict=False):
                    tag = inv[t]
                    if tag.startswith("B-"):
                        cur = [a, b, tag[2:]]
                        ments[tag[2:]].append(cur)
                    elif tag.startswith("I-") and cur and cur[2] == tag[2:]:
                        cur[1] = b
                    else:
                        cur = None
            text = text.rstrip()
            rng = random.Random(f"{src}{hint}{ci}")
            qs = []
            for t, ms in ments.items():
                qs.append({"text": rng.choice(LIST_Q).format(t=names[t]), "spans": [[a, b] for a, b, _ in ms]})
            absent = sorted(t for t in names if t not in ments)
            if qs:
                for t in rng.sample(absent, min(len(absent), rng.randint(1, n_absent))):
                    qs.append({"text": rng.choice(LIST_Q).format(t=names[t]), "spans": []})
            if qs and len(text) > 100:
                yield mkrec(src, f"{hint}{ci}", text, qs, split_hint=hint)


CONLL_NAMES = {
    "PER": "person",
    "ORG": "organization",
    "LOC": "location",
    "MISC": "miscellaneous entity (e.g. nationality, event, title)",
}
ONTO_NAMES = {
    "CARDINAL": "cardinal number",
    "DATE": "date or time period",
    "PERSON": "person",
    "NORP": "nationality, religious or political group",
    "GPE": "country, city or state",
    "LAW": "law or legal document",
    "ORG": "organization",
    "PERCENT": "percentage",
    "ORDINAL": "ordinal number",
    "MONEY": "monetary value",
    "WORK_OF_ART": "title of a work of art",
    "FAC": "facility (building, airport, road, bridge)",
    "TIME": "time of day",
    "LOC": "natural location (not a country or city)",
    "QUANTITY": "measurement or quantity",
    "PRODUCT": "product",
    "EVENT": "event",
    "LANGUAGE": "language",
}


def conll_ner(limit=None):
    """tner/conll2003 (Reuters news, CoNLL-2003 annotations; research use)."""
    yield from _tner_lists(
        "conll_ner",
        "tner/conll2003",
        [(["dataset/train.json"], "train"), (["dataset/valid.json"], "val"), (["dataset/test.json"], "train")],
        "dataset/label.json",
        CONLL_NAMES,
        limit,
    )


def ontonotes_ner(limit=None):
    """tner/ontonotes5 (OntoNotes 5.0 NER, 18 types; LDC-derived text, research use)."""
    yield from _tner_lists(
        "ontonotes_ner",
        "tner/ontonotes5",
        [
            ([f"dataset/train0{i}.json" for i in range(4)], "train"),
            (["dataset/valid.json"], "val"),
            (["dataset/test.json"], "train"),
        ],
        "dataset/label.json",
        ONTO_NAMES,
        limit,
        n_absent=2,
    )


def faitheval(limit=None):
    for i, r in enumerate(parquet_rows("Salesforce/FaithEval-unanswerable-v1.0", "data/test-00000-of-00001.parquet")):
        if limit and i >= limit:
            break
        yield mkrec("faitheval", i, r["context"], [{"text": r["question"], "spans": []}], split_hint="val")


_MRQA_LICENCE = "MRQA 2019: NewsQA research-only, NQ CC BY-SA 3.0, TriviaQA/SearchQA research, HotpotQA CC BY-SA 4.0"
REGISTRY = {
    s.name: s
    for s in [
        Source("squad2", squad2, "CC BY-SA 4.0", official_val=True),
        Source("adversarial_qa", adversarial_qa, "CC BY-SA 4.0", official_val=True),
        Source("tydi_goldp", tydi_goldp, "Apache-2.0", official_val=True),
        Source("quoref", quoref, "CC BY 4.0", official_val=True, strict_occ=False),
        Source("multispanqa", multispanqa, "CC BY-SA 4.0", official_val=True, strict_occ=False),
        Source("drop", drop, "CC BY-SA 4.0", official_val=True),
        Source("duorc", duorc, "MIT", official_val=True),
        Source("cuad", cuad, "CC BY 4.0", official_val=True, strict_occ=False),
        Source("qasper", qasper, "CC BY 4.0", official_val=True),
        Source("contract_nli", contract_nli, "CC BY 4.0", official_val=True, strict_occ=False),
        Source("subjqa", subjqa, "CC BY-SA 4.0 / Amazon-Yelp-TripAdvisor review text (research)", official_val=True),
        Source("musique", musique, "CC BY 4.0", official_val=True),
        Source("clapnq", clapnq, "Apache-2.0 (NQ passages CC BY-SA 3.0)", official_val=True, strict_occ=False),
        Source("pile_ner", pile_ner, "CC BY-NC 4.0; text from the Pile", strict_occ=False),
        Source("ropes", ropes, "CC BY 4.0", official_val=True),
        Source("covid_qa", covid_qa, "Apache-2.0 (CORD-19 text)"),
        Source(
            "conll_ner",
            conll_ner,
            "CoNLL-2003 over Reuters RCV1 text, research use",
            official_val=True,
            strict_occ=False,
        ),
        Source(
            "ontonotes_ner", ontonotes_ner, "OntoNotes 5.0 (LDC), research use", official_val=True, strict_occ=False
        ),
        Source("faitheval", faitheval, "CC BY-NC 4.0", official_val=True),
        *[
            Source(
                n,
                (
                    lambda limit=None, s=s, n=n: mrqa(
                        s, n, ("train", "val"), limit, all_occ=n in ("mrqa_triviaqa", "mrqa_searchqa")
                    )
                ),
                _MRQA_LICENCE,
                official_val=True,
            )
            for s, n in MRQA_SUBSETS.items()
        ],
        *[
            Source(
                n,
                (lambda limit=None, s=s, n=n: mrqa(s, n, ("ood",), limit)),
                "MRQA 2019 out-of-domain test",
                official_val=True,
            )
            for s, n in MRQA_OOD.items()
        ],
    ]
}
TEST_ONLY = {"faitheval"} | set(MRQA_OOD.values())
