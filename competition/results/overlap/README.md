# Overlap scan

This folder holds the stricter overlap scan of the evaluation subset against the training data.

The scan lowercases text, removes punctuation and compares runs of 30 words. `flagged_documents.json` lists the 36 evaluation documents with at least half of their words inside training documents. Each entry is the file, the document id, the share of covered words and the number of questions. They hold 37 of the 743 questions.

The `clean_*` files are the evaluation runs on the other 344 documents. GemmaSpan scores 0.7619, 0.7618 and 0.7600 on seeds 0, 1 and 2, and the base model scores 0.2747, 0.1126 and 0.3151.

The full test split was not rescanned this way.
