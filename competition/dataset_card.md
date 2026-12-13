---
tags:
  - span-extraction
  - question-answering
  - white-circle-halo-competition
---

# GemmaSpan-data

This dataset is for the White Circle Halo Competition, track `ft-gemma`. It trains [GemmaSpan-E2B](https://huggingface.co/buxtcodes/GemmaSpan-E2B), a span extraction model on Gemma 4 E2B.

The training split has 918,643 questions over 320,822 documents. 27.6% of the questions have no answer, and documents run up to 32k Gemma tokens. The counts include copies, because each source is resampled. Small sources repeat up to three times and the largest are thinned. Dev has 8,031 questions and test has 91,458 questions in 31 files.

A record is `{id, src, doc, group, questions: [{text, spans: [[char_start, char_end]], answerable}], n_tok}`, with character offsets into `doc`.

## Sources

The data comes from SQuAD 2.0, MRQA (NQ, SearchQA, NewsQA, TriviaQA, HotpotQA), DuoRC, MuSiQue, Quoref, DROP, CUAD, MultiSpanQA, CoNLL-2003, OntoNotes 5.0, ContractNLI, ROPES, CLAPnq, TyDi QA, SubjQA, Qasper, COVID-QA, AdversarialQA and Pile-NER-type, plus synthetic long-document needle questions over Wikipedia, PG19 and FineWeb-Edu passages. Pile-NER-type was labelled upstream with OpenAI gpt-3.5-turbo. The build code is `competition/dataset_code` in the public Halo fork.

## Overlap with the evaluation

The splits were made by document group and fingerprint-checked against each other for shared documents, paragraphs and question text. Train documents that near-duplicate a test document were then removed.

## Licences

Each source keeps its own licence. NewsQA and the TriviaQA and SearchQA copies are for research use or have unclear terms. CoNLL-2003 and OntoNotes 5.0 are for research use, and Pile-NER-type is CC BY-NC 4.0. Check them before any use beyond the competition.
