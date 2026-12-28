# Phase 9 report: live audit, Model page, write-up

> **Public copy:** headline titles and URLs were removed from the labeled data, so the metrics cannot be rebuilt from this repository. The checks below were made where the titles were available.

**Date:** 2026-12-28. **Status:** complete.

**Main result:** no learned model clearly beats cosine similarity, so cosine stays live.

## What was built

- **Live audit.** `hst eval live-audit` compares the live stories with the random part of the weekly labels. Uncertain pairs are used only to check calibration.
- **Model page.** `site/model.html` shows every section the spec lists. It reads only the published result files.
- **Home page.** Added source coverage for each story, a category filter, keyboard navigation, stronger contrast, a phone layout, and reduced-motion support.
- **Documentation.** Rewrote the README and added a datasheet and a methodology page. A script fills their result tables.
- **Gold label review.** The owner rechecked 93 pairs without seeing the current labels. This led to 27 story changes and a full rebuild.
- **Model fixes.** Retrained LightGBM, because the committed model could not be reproduced. Gave it its own threshold, `tau_gbm`, so tuning it no longer changes the live site. Retrained the cross-encoder on the corrected labels.
- **Cleanup.** Removed 15 unused definitions and pinned `torch` and `transformers`.

## How to run it

The [README](../README.md#12-reproducing-it) lists the commands to install the project, rebuild the results, and view the site.

## Acceptance

| Check | Result | Evidence |
| --- | --- | --- |
| A test fails if a metric value is hard-coded in `site/` | Pass | `tests/test_phase9_site.py` |
| A fresh clone reproduces `metrics.json` within a documented tolerance | Pass, with limits | Clean clones on Windows with Python 3.12 and 3.14 matched every rebuilt metric exactly. The documented tolerance is 0.001. Cross-encoder results were not re-run, and clustering has not been compared on Linux. |
| The Model page works with an empty or partial `metrics.json` | Pass | Checked in a browser with missing data. There is no automated browser test. |
| Tests and lint | Pass | All 196 tests pass, including in both clones. `ruff check .` is clean. CI has not run on this branch, because it has not been pushed. |
| Owner's license | Done | MIT for the code and CC BY 4.0 for the labels and documentation |
| Owner's narrative | Done | README and datasheet |

## Results

Square brackets hold 95% intervals. All values are in `eval/gold/metrics.json`.

**Held-out stories (610 pairs)**

| Method | Ranking pairs (PR-AUC) | Difference from cosine | Grouping stories (B-cubed F1) |
| --- | --- | --- | --- |
| Cosine (live) | 0.967 [0.906, 0.991] | n/a | 0.931 [0.883, 0.973] |
| LightGBM | 0.962 [0.916, 0.988] | -0.005 [-0.022, +0.030] | 0.939 [0.889, 0.980] |
| Cross-encoder | 0.967 [0.895, 0.996] | +0.000 [-0.043, +0.037] | 0.915 [0.871, 0.962] |
| LightGBM + cross-encoder | 0.964 [0.909, 0.990] | -0.003 [-0.024, +0.031] | 0.926 [0.883, 0.964] |

**Other checks**

| Check | Result | Command |
| --- | --- | --- |
| Final week, PR-AUC (161 pairs) | Cosine 0.997 [0.990, 1.000]; LightGBM 0.962 [0.690, 1.000] | `hst eval pair` |
| Live audit precision | 11 of 11 grouped pairs correct, 1.000 [0.741, 1.000] | `hst eval live-audit` |
| Live audit recall | 11 of 15 matches found, 0.733 [0.480, 0.891] | `hst eval live-audit` |
| LightGBM calibration error, before and after | Held-out stories 0.052 and 0.063; final week 0.025 and 0.094 | `hst eval pair` |
| Same-story pairs found by the candidate search | 0.756 [0.650, 0.918] | `hst eval blocking-recall` |
| Relabeling agreement on 100 mostly hard pairs | 0.760 [0.680, 0.840]; kappa 0.332 [0.145, 0.523] | `hst eval agreement --pairs eval/gold/agreement_original_labels.jsonl` |

The held-out table comes from `hst eval pair`, `hst eval cluster`, and `hst eval stack`. These scores cannot be compared with earlier phases, because the labels and splits changed.

## Main decisions

The full list is in [DECISIONS.md](DECISIONS.md).

- Read the live audit from the existing `eval/weekly/` files instead of keeping a second copy in `eval/audit/`.
- Rank models on raw scores and show calibrated scores beside them. Calibration creates ties that lower PR-AUC. This choice was made after seeing the test results.
- Keep the annotation guide's narrow definition of a story.
- Keep measuring relabeling agreement against the original labels, because the corrected labels would inflate it.
- Leave `active_model` on the cosine baseline.

## Risks and open questions

- **The labels probably favor cosine.** They started from its groups, and most stories are unchanged. Only 93 pairs were rechecked, and models chose most of them, so the corrections probably raise model scores.
- **Many publishers' terms restrict this use.** A review on 2026-12-28 led the owner to turn off 18 feeds, leaving six on. The labeled set and the results above still use headlines from the feeds that are now off. Only 244 of the 1,000 labeled headlines come from the six that remain.
- **The live audit is small.** No wrongly grouped pair was found, but only 11 audited pairs were grouped together.
- **Calibration does not help.** It increased LightGBM's calibration error on both test sets.
- **The weekly review compares calibrated LightGBM scores with cosine.** This understates LightGBM and should be fixed before any promotion decision.
- **The candidate search misses matches.** No model can recover a pair it is never shown.
- **Replay stability results are missing.** They dropped out of `metrics.json` on December 21, and `hst eval cluster` removes them each time it runs.
- **Promotions appear as stories.** A betting promotion ranked fifth on the live site during this phase.
- **The released cross-encoder weights are out of date.** They were trained on the old labels. Nothing live uses them.

## Needed from the owner

1. Publish this title-free copy. The Model page goes live with its first pipeline run.
2. After that run, open the Model page and try the README steps for viewing the site locally. They need two files that are not published yet.
3. Decide whether to continue the weekly labeling. It needs headline titles, so it cannot run in this repository.

## Proposed next phase

Phase 10, the growth forecasting scoreboard, is optional. Before starting it, fix the weekly review comparison and let a few more weeks of audit labels build up.
