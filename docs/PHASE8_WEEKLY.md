# Phase 8 weekly review loop

The weekly workflow reads the current headline history from the `data` branch, evaluates a candidate model against the fixed gold data, and scores blocking candidates from the latest configured window. It does not update `active_model` or modify the fixed gold labels or splits.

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

## Learning curve and temporal drift

`python -m hst eval learning-curve` now refits the pair feature extractor on each story-disjoint training subset and uses the fixed-parameter LightGBM learner over the full feature set. Cross-partition pairs are excluded; random and uncertainty acquisition are compared on the same held-out stories.

`python -m hst eval temporal-drift` reads the weekly bundle manifest. It uses only non-ambiguous **random** labels as each week's evaluation set; prior random and uncertainty labels may train later weeks. It reports per-week PR-AUC and story-bootstrap intervals for:

- **Frozen:** train on the earliest available labeled week.
- **Rolling:** train on the previous `--rolling-weeks` weeks.
- **Expanding:** train on all prior weeks.

All protocols exclude training pairs that share an endpoint headline or tracked story with that week's evaluation pairs. Weeks without both classes or enough leakage-free training data are reported as skipped, not replaced with placeholder metrics. The experiment needs multiple manually labeled weeks; one week's artifact alone cannot produce a supervised drift comparison.

The random sample is uniform over the generated blocking-candidate pool; its pairs are not subject to the per-story cap, which is applied only to the uncertainty-selected portion. It is not an estimate over all possible headline pairs. Increase the random audit size if weekly samples repeatedly lack both classes. Keep the uncertainty-selected portion for training, not unbiased performance claims.
