# Result evidence

This folder holds the logs behind the numbers in `competition/submission.yaml` and `competition/SUBMISSION.md`.

| Folder | What it shows |
|---|---|
| `rtx3090ti` | The six evaluation runs behind the result points, seeds 0, 1 and 2 for the base model and for GemmaSpan, on one RTX 3090 Ti. |
| `h100` | The same command rerun on one H100 80GB in the Halo `hopper-1.3.0` image from a clean checkout of the base commit. `evals.json` and `evals.log` hold the evaluation runs, and `smoke4.json` and `smoke4.log` hold a 4 step training smoke run, its resume and its checkpoint evaluation. |
| `full_test` | The per file scores of the full held-out test split, 31 files and 91,458 questions, with macro score 0.5891. |
| `training` | The trainer state of the final checkpoint, 1,819 steps and one epoch. The released weights are that checkpoint. |

The H100 runs used the pinned commit `74e0936c8935` of the public fork. The `halo`, `scripts` and `examples` folders are identical at the final pinned commit `31f1df1b2ca4`, so the evaluation code is the same.
