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
