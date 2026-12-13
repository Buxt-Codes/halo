"""Final held-out files and the exact-document safety net: copies the test files into dataset/test and writes
work/train_before_resample.jsonl, the combined train without any document whose normalised text equals a test, dev or
cal document."""

import glob
import hashlib
import logging
import os
import shutil
from concurrent.futures import ProcessPoolExecutor

import fingerprints as fp
from records import ASSEMBLED, DATASET, WORK, byte_ranges, read_lines_range

logger = logging.getLogger(__name__)


def _h64(s):
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8", "surrogatepass"), digest_size=8).digest(), "little")


def _doc_hashes(a):
    p, s, e = a
    return [_h64(fp.norm_str(r["doc"])) for _, r in read_lines_range(p, s, e)]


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
