"""Haystack filler: unlabelled natural text from Wikipedia, PG19 and FineWeb-Edu, cut into passages with Gemma token
counts. Train and test filler come from disjoint shards or hash bands; work/filler/<family>_<split>.jsonl."""

import logging
import os
import re
from concurrent.futures import ProcessPoolExecutor

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from records import FILLER, jl_write, tokenizer, uniform_hash

logger = logging.getLogger(__name__)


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
