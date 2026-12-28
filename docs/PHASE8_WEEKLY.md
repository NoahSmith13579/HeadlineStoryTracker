# Phase 8 weekly review loop

> **Public copy:** the weekly workflow needs the unpublished headline titles, so `weekly.yml` is not included here. This page records how it works.

The weekly workflow reads the current headline history from the `data` branch, evaluates a candidate model against the fixed gold data, and scores blocking candidates from the latest configured window. It does not update `active_model` or modify the fixed gold labels or splits.

## The weekly candidate

`weekly.yml` runs `python -m hst eval pair --weekly-manifest eval/weekly/manifest.jsonl`. The candidate GBM trains on the gold training split plus every usable archived weekly label (non-ambiguous, both sampling arms) from weeks **before** the latest archived week. The latest week is held out: the candidate and cosine are both scored on its random audit, reported in `metrics.json` under `pair_level.weekly_labels.latest_week_evaluation` with a paired story-bootstrap difference, and printed in the run log. Weekly labels never enter validation, the fixed test split, or the temporal-holdout model. Run without `--weekly-manifest`, `eval pair` stays gold-only; that is how the committed `models/` files are built.

Read the comparison as you would the drift results: at about 40 random pairs a week the interval is wide, so look for a consistent sign over several weeks rather than one week's value.

## Review and archive active labels

Download the `weekly-candidate-<run-id>-<run-attempt>` artifact. It contains:

- `scratch/weekly/active_pairs.jsonl`: selected pairs, their model scores, and `sampling` (`random` or `uncertain`).
- `scratch/weekly/active_relabels.jsonl`: a clean blank relabel template for the agreement relabel process.
- `scratch/weekly/headlines.jsonl` and `stories.jsonl`: the exact snapshot and tracked story assignments used for selection.
- `scratch/weekly/manifest.json`: the bundle ID, ISO week, model hash, and counts.

After labeling the template, archive that review bundle from the repository root:

```powershell
python -m hst labeling import-active `
  --selected scratch/weekly/active_pairs.jsonl `
  --relabels path\to\completed-relabels.jsonl `
  --snapshot scratch/weekly/headlines.jsonl `
  --stories scratch/weekly/stories.jsonl `
  --score-manifest scratch/weekly/manifest.json `
  --weekly-dir eval/weekly
```

The command writes `eval/weekly/runs/<bundle-id>/` and adds a row to `eval/weekly/manifest.jsonl`. It keeps the random/uncertainty provenance, excludes ambiguous or unlabeled rows from training data, and refuses duplicate bundles or inconsistent endpoints. Commit `eval/weekly/` so the next run can avoid selecting already-labeled pairs and use the archived weeks. Do not copy these active labels into the fixed gold test set.

## Learning curve, drift, weak labels, and health trends

`python -m hst eval drift` writes the unsupervised per-week signals for the gold snapshot and the spec's gold-week drift (`drift.gold_weeks`): each gold story belongs to the ISO week of its earliest headline, cross-week pairs are excluded, and frozen, rolling and expanding models are compared with cosine on the same pairs. It keeps the weekly-bundle comparison below intact.

`python -m hst eval weak-ablation` writes `weak_label_ablation`: a fixed LightGBM trained on the gold split with and without weak pairs (the audited weak-pair file and the current generator), scored on the fixed group test. Weak labels remain excluded from training.

Each hourly pipeline run records its drift signals (top-neighbor cosine, singleton rate, mean cluster size, out-of-vocabulary rate against the gold training vocabulary) in `state/health_history.jsonl`, folds its window centroid into `state/drift_centroids.json`, and rebuilds the weekly trend rows in `state/drift_weekly.json` and `health.json` (`drift_trends`, including the centroid cosine between consecutive weeks).

`python -m hst eval learning-curve` now refits the pair feature extractor on each story-disjoint training subset and uses the fixed-parameter LightGBM learner over the full feature set. Cross-partition pairs are excluded; random and uncertainty acquisition are compared on the same held-out stories.

`python -m hst eval temporal-drift` reads the weekly bundle manifest. It uses only non-ambiguous **random** labels as each week's evaluation set; prior random and uncertainty labels may train later weeks. It reports per-week PR-AUC and story-bootstrap intervals for:

- **Frozen:** train on the earliest available labeled week.
- **Rolling:** train on the previous `--rolling-weeks` weeks.
- **Expanding:** train on all prior weeks.

The live cosine baseline (MiniLM cosine, which needs no training) is scored on the same random audits under `baseline`, including the first labeled week. Each protocol week also reports `difference_vs_cosine`: its PR-AUC minus cosine's on identical pairs, with a paired story-bootstrap interval. The protocol models train only on archived weekly labels, not the gold set, so they measure how a recently trained model carries forward rather than the promotable gold-trained GBM.

All protocols exclude training pairs that share an endpoint headline or tracked story with that week's evaluation pairs. Weeks without both classes or enough leakage-free training data are reported as skipped, not replaced with placeholder metrics. The experiment needs multiple manually labeled weeks; one week's artifact alone cannot produce a supervised drift comparison.

The random sample is uniform over the generated blocking-candidate pool; its pairs are not subject to the per-story cap, which is applied only to the uncertainty-selected portion. It is not an estimate over all possible headline pairs. The workflow selects 30 uncertainty and 40 random pairs per week (70 in total). Increase the random audit size if weekly samples repeatedly lack both classes. Keep the uncertainty-selected portion for training, not unbiased performance claims.

## Live audit

After archiving a week's labels, run `python -m hst eval live-audit`, then `python scripts/render_readme_tables.py`, and commit `eval/gold/metrics.json`, `README.md`, and `docs/DATASHEET.md`. It writes `live_audit`: precision and recall of the live story assignments on random pairs, per week and cumulatively. Uncertainty-sampled pairs appear only in `uncertainty_calibration`. Run it with the committed gold-only GBM; it refuses a model trained on weekly labels.
