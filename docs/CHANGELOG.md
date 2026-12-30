# Changelog

## 2026-11-19 - Phase 0

- Added the repository scaffold, schema models, CLI stubs, placeholder site, CI, and pipeline skeleton.

## 2026-11-19 - Phase 1

- Added RSS/Atom ingestion, cleaning, URL canonicalization, timestamp handling, duplicate tracking, retention, and health JSON.
- Added 25 candidate outlets with terms approval left unchecked.
- Added recorded feed fixtures and 56 passing tests.

## 2026-11-19 - Phase 2

- Added cosine embedding blocking, sparse average-linkage clustering, story tracking, and static publishing.
- Added a live story list and detail dialog.
- Changed the pipeline schedule to every 8 hours.
- Fixed pipeline package installation and verified a live Pages deployment.
- Set the pipeline schedule to hourly at minute 30 after no scheduled event appeared.
- Clamped cosine-derived distances to prevent floating-point scores above 1 from breaking clustering.
- Filtered embedding and clustering inputs to the 72-hour window, persisted story tracking state on `data`, and excluded temporary embedding artifacts from data-branch commits.
- Corrected medoid embedding alignment, c-TF-IDF keywords, stable first-seen timestamps, merge/split/archive handling, and clustering health metrics.

## 2026-11-20 - Phase 3 implementation (human gate pending)

- Added balanced snapshot selection, baseline seed generation, story-to-pair export, and pair schema validation.
- Added pair/cluster metrics, story bootstrap intervals, grouped/temporal splits, agreement sampling and scoring, and blocking-recall reporting.
- Added a local autosaving story/pair labeling UI and a draft annotation guide.
- Added per-story review status, headline/story progress, and previous/next/next-unreviewed navigation to the labeling UI.
- Added a filterable story overview and session undo/redo for story-label edits.
- Added Phase 4 split generation with fixed story-grouped 60/20/20 partitions and a latest-ISO-week temporal holdout.
- The repository currently has only two distinct headline dates; no gold snapshot or labels were fabricated. The owner labeling gate remains.
- Reduced the minimum snapshot history from four to two ISO weeks at the owner's request; the 800-headline minimum is unchanged.

## 2026-12-01 - Phase 4 implementation

- Added the 25-feature symmetric pair extractor with train-only TF-IDF and source-prior fitting.
- Added standardized logistic regression, LightGBM with a scikit-learn fallback, isotonic JSON calibration, tuned cosine thresholds, and pair-evaluation CLI support.
- Generated and verified the fixed story-grouped 60/20/20 split and latest-ISO-week temporal holdout.
- Added model-card, calibration, feature-importance interfaces, and error export support.
- The owner still must fill `eval/errors.csv` cause labels before the human Phase 4 gate is complete.

## 2026-11-30 - Refreshed Phase 4 outputs after gold revision

- Regenerated pair labels and fixed splits from the updated story annotations, then refreshed agreement, blocking-recall, pair evaluation, model, calibrator, model card, and error-review outputs.
- Kept the headline snapshot, blocking candidate set, and prior round metric snapshots unchanged because they were not edited.
- Fixed isotonic calibration to serialize sklearn's sorted fitted thresholds and added regression tests for unsorted score inputs; reran Phase 4 evaluation.
- Pinned and installed `en_core_web_sm`, made missing-model errors explicit, treated empty entity/number overlaps as no evidence, cached entity extraction, and retrained/evaluated Phase 4.

## 2026-12-01 - Phase 4 evaluation reliability

- Added real primary/secondary sentence embeddings, validation-selected thresholds and calibration, story-disjoint grouped LightGBM search, class-weight comparison, feature ablations, and paired story-bootstrap confidence intervals for group and temporal tests.
- Added fixed-split completeness and leakage checks; preserved error causes when the same pair remains the same error type.
- Recorded assumptions and regenerated the model, calibrator, model card, metrics, and error-review CSV from the reviewed gold labels.
- Batched entity extraction and kept TF-IDF similarities sparse; cold-start scoring of 5,000 pairs measured 4.45 seconds.

## 2026-12-01 - Phase 5 implementation

- Added probability-aware average, single, and complete-linkage clustering, cluster-threshold tuning, and B-cubed/story-bootstrap cluster evaluation helpers.
- Added common Phase 5 baseline method interfaces for cosine, TF-IDF, near-exact title, HDBSCAN, and LightGBM probability clustering.
- Added the `hst replay` command, chaining-case export support, and `hst eval cluster` CLI integration for tuning and metrics/model-card persistence.

## 2026-12-01 - Phase 5 completion

- Tuned and persisted `tau_cluster=0.5` from group-validation LightGBM probabilities; compared all six clustering methods on the fixed group-test and temporal-holdout splits with 1,000 story-bootstrap replicates.
- Recorded B-cubed F1 of 0.9536 for LightGBM average linkage on group test and 0.9889 on temporal holdout; persisted full metrics and intervals in the evaluation outputs.
- Completed 336 hourly replay iterations for each method over Nov 17–30 and persisted per-method runtime and stability summaries.
- Refreshed five labeled chaining examples with headline titles and cached repeated pair features during LightGBM replay.

## 2026-12-01 - Phase 6 implementation

- Added a Colab cross-encoder notebook for fixed-split training with three seeds and documented five-fold grouped OOF stacking.
- Added lazy CPU batch inference, dynamic int8 quantization support, latency measurement, and a GitHub Release publication script.
- Added grouped OOF leakage assertions and cross-encoder feature stacking helpers.
- Added `cross_encoder_level` metric/model-card integration and the `python -m hst cross-encoder` scoring command.
- No cross-encoder weights or measured training metrics are committed; owner-run training and release publication remain a human gate.
- Added local CPU/CUDA training via `python -m hst train-cross-encoder`; the notebook now only launches the same local CLI.
- Expanded grouped OOF generation to score cross-fold negative pairs using models that exclude both endpoint folds, enabling complete training-pair coverage without endpoint-story leakage.
- Added `hst eval stack` to train LightGBM with complete grouped OOF scores, validate calibration and thresholds on group validation, and report group-test and clean-subset metrics with story-bootstrap intervals.
- Added CPU FP32/dynamic-int8 latency and quality benchmarking per 5,000 candidate pairs, plus group-test cluster-level evaluation for cross-encoder, LightGBM, and stacked scorers.
- Converted one-logit cross-encoder outputs to sigmoid probabilities before scoring; added a reuse-final-model option to regenerate OOF scores without replacing published weights.

## 2026-12-01 - Phase 7 implementation

- Added production GBM scoring, probability/embedding guards, baseline fallback, shadow partition logging, and model-version propagation to published stories and health JSON.
- Added reversible `active_model` promotion support in the pipeline and site fallback reporting.
- Added a fixed golden-cluster verification script and explicit shadow and probability guard tests.

## 2026-12-08 - Phase 8 implementation

- Added weekly candidate retraining/evaluation workflow with artifact upload and manual owner review issue creation.
- Added uncertainty/random pair selection, weak-positive pair generation, learning-curve experiments, and per-week drift reporting.
- Added Phase 8 CLI subcommands for active selection, weak labels, learning curves, and drift.

## 2026-12-14 - Phase 8 reliability follow-up

- Recorded the weak-label audit: 1/47 usable pairs were positive; URL-slug matches were 0/46 and three `dup_of` pairs pointed outside the snapshot.
- Disabled URL-slug weak positives and filtered `dup_of` pairs to endpoints present in the supplied snapshot; weak labels remain excluded from training.
- Fixed active-selection story caps for cross-story pairs and require supplied model probabilities instead of treating cosine as probability.
- Reworked learning-curve sampling so training and test pairs are disjoint by endpoint story, and removed placeholder overall drift intervals.
- Persisted compact weekly drift summaries rather than full embedding centroids; supervised comparisons remain explicitly uncomputed without multiweek labels and model scores.
- Added a per-pair split audit; the active annotations do not overwrite gold labels or alter fixed partitions.
- Added current-window candidate scoring and a versioned active-label archive; random audits are sampled independently of uncertainty selection and retain sampling provenance.
- Refit the full pair feature extractor for each learning-curve subset and added frozen, rolling, and expanding temporal evaluations over week-specific audit bundles.

## 2026-12-21 - Cluster bootstrap interval fix

- Fixed `bootstrap_clusters_by_story`: it now resamples connected components of stories joined by a shared predicted cluster and tags each drawn copy, instead of resampling single stories whose duplicates merged and whose cross-story merge errors were dropped. Reports `n_resampling_units`.
- Regenerated `cluster_level` (`eval cluster`) and `cross_encoder_level` (`eval stack`) intervals in `metrics.json` and the model card; point estimates are unchanged and every ARI and B-cubed F1 estimate now lies inside its interval (group-test GBM ARI 0.727, previously [0.774, 0.982], now [0.636, 0.907]).
- Added regression tests for interval coverage with merge errors and for retaining merge errors.

## 2026-12-28 - Phase 8 drift baseline and audit rebalance

- `eval temporal-drift` now scores the live cosine baseline on each week's random audit (`baseline`) and adds `difference_vs_cosine` (paired PR-AUC difference with a paired story-bootstrap interval) to every protocol week; added `paired_average_precision_difference` in `eval/drift.py`.
- `weekly.yml` now selects 30 uncertainty + 40 random pairs (was 50 + 20), keeping 70 labels a week.
- First supervised drift result over W51-W52 (59 random audit pairs): cosine PR-AUC 0.967 [0.733, 1.0] on W52 vs 0.691 [0.167, 1.0] for the weekly-label-trained model; paired difference -0.276 [-0.80, 0.00]. With one prior week, frozen, rolling and expanding coincide.
- Added tests for the baseline, paired differences, and misaligned baseline scores.

## 2026-12-28 - Phase 8 completion

- `eval pair --weekly-manifest` (used by `weekly.yml`) trains the weekly candidate on gold plus earlier weeks' labels and reports `pair_level.weekly_labels.latest_week_evaluation`: candidate vs cosine PR-AUC on the held-out latest week's random audit, with a paired interval. Shared weekly-bundle loading moved to `hst/eval/weekly.py`. The review issue log now prints this comparison.
- `eval drift` now runs the spec's gold-week drift (`drift.gold_weeks`) and preserves the weekly-bundle `supervised_comparison`.
- Added `eval weak-ablation` and the `weak_label_ablation` metrics block.
- Pipeline runs record out-of-vocabulary rate and weekly centroids, and publish weekly drift trend rows in `health.json` (`drift_trends`) and `state/drift_weekly.json`.
- Results (re-runnable with the commands above):
  - Gold-week drift (`eval drift`): trained on W47, the GBM trails cosine on W48 (AP 0.741 vs 0.873, difference -0.132 [-0.197, -0.049]); retrained on W47-W48 it matches cosine on W49 (0.975 vs 0.979, -0.004 [-0.022, 0.015]).
  - Weak ablation (`eval weak-ablation`): gold-only AP 0.916; adding 63 usable audited weak pairs changes AP by -0.008 [-0.023, 0.012]; the current generator adds no usable pairs.
  - Weekly candidate (local `eval pair --weekly-manifest` into `scratch/`): 139 W51 labels added to 4,085 gold training pairs raise group-test AP from 0.884 to 0.896 (cosine 0.908); on the W52 random audit the candidate scores 0.791 vs cosine 0.967 (difference -0.176 [-0.67, 0.00], n=19).
- Added tests for weekly splits, latest-week evaluation, gold-week evaluation, weak-pair filtering, and drift trends.

## 2026-12-28 - Phase 9 started: live audit and calibration bins (in progress)

- Added `eval live-audit`: weekly and running precision/recall of the live story assignments on random audit pairs, written to `live_audit`. Uncertainty-sampled pairs only feed a separate GBM calibration check.
- First result (W51-W52, 59 random pairs): precision 11/11 (Wilson 95% [0.741, 1.0]), recall 11/15 = 0.733 [0.480, 0.891].
- `eval pair` now also writes uncalibrated GBM reliability bins under `calibration.<split>.uncalibrated`.
- Found that the committed GBM and `pair_level` metrics could not be reproduced: they predated the deterministic entity tie-break in commit `6c8ae02`. Retrained with `eval pair`, then reran `eval cluster`, `eval stack`, and `eval live-audit`. Repeated runs in the same environment now give byte-identical models.
- Split the clustering threshold: `tau_gbm` (0.667, written by `eval cluster`) applies to GBM probabilities; `tau_cluster` (0.5) stays the live cosine threshold and is no longer written by any command. On a copy of the current `data` branch the live baseline clusters are identical before and after.
- Group-test results after retraining: GBM PR-AUC 0.890 (was 0.884) vs cosine 0.908; GBM cluster B-cubed F1 0.964 (was 0.954) vs cosine 0.971; stacked PR-AUC 0.881 (was 0.890), now below the GBM alone. `active_model` is unchanged.
- Calibration raises the GBM's expected calibration error on both test splits: group test 0.034 raw vs 0.084 calibrated, temporal holdout 0.048 vs 0.067.
- Shadow-log agreement before and after this change is not comparable, because both the GBM and its threshold changed.
- Built `site/model.html` (`model.js`, `model.css`): every section renders only from `metrics.json` and `health.json`, and shows a short note when its data is missing.
- `publish` now copies `eval/gold/metrics.json` to the site and adds `run.n_headlines_last_24h` to the published `health.json`. Added `eval errors`, which writes the owner-reviewed causes in `eval/errors.csv` to the `error_taxonomy` block; rerun it after editing causes.
- Rebuilt the home page: a source-coverage strip per story (one cell per source, grouped by category), a source-category filter, arrow-key navigation, a skip link, readable contrast, reduced-motion support, and a phone layout. `publish` writes `sources.json` (enabled sources with their category). Headline links now accept only http(s) URLs.
- `eval pair` and `eval stack` now also report ranking on raw scores (`raw_ranking`) with paired differences from cosine. Isotonic calibration merges the GBM's 428 distinct group-test scores into 27 levels, and those ties lower PR-AUC. On raw scores the GBM scores 0.916 (difference from cosine +0.008 [-0.024, 0.037]), the stack 0.926 (+0.018 [-0.009, 0.047]), and the cross-encoder 0.955 (+0.047 [-0.070, 0.108]). No learned model shows a clear difference from cosine. This replaces the earlier reading, from calibrated scores, that the GBM ranks worse than cosine.
- Added `scripts/render_readme_tables.py` (`--check` for CI), which fills the tables in `README.md` and `docs/DATASHEET.md` from committed result files. Rewrote the README to the Project Guide outline with marked owner sections, and wrote `docs/DATASHEET.md` and `docs/METHODOLOGY.md`.
- Documented two gold-label problems: 764 of 792 stories are identical to the cosine seed, which probably favors cosine in comparisons, and some different-story labels look wrong.
- Added `scripts/build_label_review.py` and generated a blind 93-pair gold-label review list (`eval/gold/label_review.jsonl`) with a separate key. No gold labels have changed.
- Pinned `torch` and `transformers` in `requirements.txt` to the versions used for the committed results, so later installs do not pick up different releases.
- Checked reproduction from fresh clones on Windows with Python 3.12 and 3.14: all tests passed, and every metric the README commands rebuild matched exactly. Compared with the weekly workflow on Linux and Python 3.11, the same pair training differed by at most 0.000004 and the learning curve by at most 0.0002. Documented the tolerance and the supporting commands in the README.
- Removed 15 unused functions, aliases, and constants. Tests that only covered them were removed or moved to the code in use. The rebuilt LightGBM model and pair metrics are unchanged.
- Applied the 27 owner-approved changes in `eval/gold/story_changes.csv` with `scripts/apply_story_changes.py` (792 to 773 stories), then rebuilt pairs, splits, the LightGBM model, `tau_gbm`, metrics, and error review. On the new splits LightGBM and cosine score about the same. Cross-encoder results are removed until it is retrained. Most rows in `eval/errors.csv` need a cause again.
- Retrained the cross-encoder on the corrected labels and restored its results. It and the combined model rank held-out pairs about as well as cosine. The owner sorted all 50 errors into causes. The released weights are still the earlier version.
- Wrote `docs/PHASE9_REPORT.md` and repeated the clean-clone check on the corrected labels: every rebuilt metric matched exactly on Python 3.12 and 3.14.
- Added an MIT `LICENSE` for the code and stated CC BY 4.0 for the labels, splits, and documentation. Headlines and URLs are excluded.
- Turned off 18 enabled feeds: 17 whose publishers' terms appear to restrict this use, and Politico by the owner's decision. France 24 stays off. Reasons are in `tos_note` in `config/sources.yaml`; six feeds stay on.

## 2026-12-28 - Public copy without headline titles

- Removed the gold and weekly headline snapshots, and the titles in `eval/errors.csv`, `eval/gold/story_changes.csv`, and `docs/figures/chaining_cases.json`. Labels keep headline IDs.
- Added `eval/gold/snapshot_summary.json` (counts and dates only), which the datasheet tables now use.
- Skipped background GBM scoring when the gold snapshot is absent, and removed the weekly workflow, because both need the titles.
- Corrected the Model page, README, and methodology, which still said LightGBM scores every live run in the background.
- Reworded the live audit descriptions in the past tense, because weekly labeling has stopped.

## 2026-12-30 - Clearer drift and ablation results

- Rewrote the drift card on the Model page: shorter text, a one-line result per chart read from the paired intervals, and only one retrained version in the charts (the recent-weeks version stays in the data table). The feature group card is now titled "Feature group ablation". The README uses the same wording.
