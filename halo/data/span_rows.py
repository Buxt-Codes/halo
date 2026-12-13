"""Span extraction rows: a record (one document, many questions) becomes token groups, a prefix then one block per
question ending in its readout token, and groups pack into rows of at most ``max_length`` tokens, first fit decreasing
within a window, so every micro-batch holds about the same token count."""

import bisect
from dataclasses import dataclass, field
from typing import Any

SYSTEM_PROMPT = "Highlight the spans of the document that answer each question."
DOCUMENT_HEADER = "\n\nDocument:\n"
QUESTION_PREFIX = "\n\nQuestion: "
QUESTION_SUFFIX = "\nHighlight:"
PACKING_WINDOW = 256


@dataclass
class Group:
    """One document prefix and its question blocks, all token ids local to the group."""

    prefix_ids: list[int]
    doc_start: int
    question_ids: list[list[int]] = field(default_factory=list)
    spans: list[list[tuple[int, int]]] = field(default_factory=list)
    answerable: list[bool] = field(default_factory=list)

    @property
    def length(self) -> int:
        return len(self.prefix_ids) + sum(len(q) for q in self.question_ids)


def _token_range(starts: list[int], ends: list[int], char_start: int, char_end: int) -> tuple[int, int] | None:
    """Inclusive token range overlapping the character range ``[char_start, char_end)``, ``None`` if it covers none."""
    first = bisect.bisect_right(ends, char_start)
    last = bisect.bisect_left(starts, char_end) - 1
    return (first, last) if first <= last and first < len(starts) else None


def tokenize_record(record: dict[str, Any], tokenizer, max_length: int) -> list[Group]:
    """Groups of one record. A question that cannot fit a row beside the document is dropped, and so is an answerable
    one whose spans map to no token."""
    header = f"{SYSTEM_PROMPT}{DOCUMENT_HEADER}"
    encoded = tokenizer(header + record["doc"], add_special_tokens=False, return_offsets_mapping=True)
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    prefix_ids = bos + encoded["input_ids"]
    offsets = encoded["offset_mapping"]
    starts, ends = [s for s, _ in offsets], [e for _, e in offsets]
    doc_char = len(header)
    doc_start = len(bos) + bisect.bisect_right(ends, doc_char)

    blocks = []
    for question in record["questions"]:
        block = tokenizer(QUESTION_PREFIX + question["text"] + QUESTION_SUFFIX, add_special_tokens=False)["input_ids"]
        answerable = bool(question.get("answerable", bool(question.get("spans"))))
        token_spans = [
            _token_range(starts, ends, doc_char + s, doc_char + e) for s, e in question.get("spans", []) if e > s
        ]
        spans = [(len(bos) + a, len(bos) + b) for a, b in filter(None, token_spans)] if answerable else []
        if answerable and not spans:
            continue
        blocks.append((block, spans, answerable))

    groups = []
    current = Group(prefix_ids, doc_start)
    for block, spans, answerable in blocks:
        if len(prefix_ids) + len(block) > max_length:
            continue
        if current.length + len(block) > max_length:
            groups.append(current)
            current = Group(prefix_ids, doc_start)
        current.question_ids.append(block)
        current.spans.append(spans)
        current.answerable.append(answerable)
    if current.question_ids:
        groups.append(current)
    return groups


def _pack_window(groups: list[Group], max_length: int) -> list[list[Group]]:
    rows: list[list[Group]] = []
    room: list[int] = []
    for group in sorted(groups, key=lambda g: -g.length):
        for i, free in enumerate(room):
            if group.length <= free:
                rows[i].append(group)
                room[i] -= group.length
                break
        else:
            rows.append([group])
            room.append(max_length - group.length)
    return rows


def build_row(groups: list[Group]) -> dict[str, list]:
    """The row's per-token layout arrays and per-question targets, indices global to the row."""
    row: dict[str, list] = {
        "input_ids": [],
        "position_ids": [],
        "group_ids": [],
        "segment_ids": [],
        "question_index": [],
        "question_doc_start": [],
        "question_doc_length": [],
        "question_answerable": [],
        "span_question": [],
        "span_start": [],
        "span_end": [],
    }
    for g, group in enumerate(groups):
        base = len(row["input_ids"])
        prefix = len(group.prefix_ids)
        row["input_ids"] += group.prefix_ids
        row["position_ids"] += range(prefix)
        row["group_ids"] += [g] * prefix
        row["segment_ids"] += [0] * prefix
        cursor = base + prefix
        for k, (block, spans, answerable) in enumerate(
            zip(group.question_ids, group.spans, group.answerable, strict=False)
        ):
            question = len(row["question_index"])
            row["input_ids"] += block
            row["position_ids"] += range(prefix, prefix + len(block))
            row["group_ids"] += [g] * len(block)
            row["segment_ids"] += [k + 1] * len(block)
            row["question_index"].append(cursor + len(block) - 1)
            row["question_doc_start"].append(base + group.doc_start)
            row["question_doc_length"].append(prefix - group.doc_start)
            row["question_answerable"].append(int(answerable))
            for start, end in spans:
                row["span_question"].append(question)
                row["span_start"].append(base + start)
                row["span_end"].append(base + end)
            cursor += len(block)
    return row


ROW_KEYS = tuple(build_row([]))


def pack_records(batch: dict[str, list], tokenizer, max_length: int) -> dict[str, list]:
    """``Dataset.map(batched=True)`` function over a window of records: every output row is one packed row. A window
    that loses everything returns empty columns."""
    groups: list[Group] = []
    for i in range(len(batch["doc"])):
        record = {key: values[i] for key, values in batch.items()}
        groups += tokenize_record(record, tokenizer, max_length)
    rows = [build_row(row_groups) for row_groups in _pack_window(groups, max_length)]
    return {key: [row[key] for row in rows] for key in ROW_KEYS}
