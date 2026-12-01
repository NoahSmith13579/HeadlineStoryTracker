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
- Added Phase 4 split generation with fixed story-grouped 60/20/20 partitions and a latest-ISO-week temporal holdout.
- The repository currently has only two distinct headline dates; no gold snapshot or labels were fabricated. The owner labeling gate remains.
- Reduced the minimum snapshot history from four to two ISO weeks at the owner's request; the 800-headline minimum is unchanged.
