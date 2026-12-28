# Local labeling tool

The tool is static and keeps working labels in this browser's `localStorage`. It sends no
annotation data to a server. Export `stories.jsonl` regularly and keep a backup.

## Prepare a gold snapshot

The `data` branch is a separate repository. Clone it beside the code checkout, then choose a
date range that includes at least two ISO weeks, a breaking-news period, and quiet days:

```powershell
git clone --depth 1 --branch data https://github.com/NoahSmith13579/HeadlineStoryTracker.git data
python -m hst labeling snapshot --start YYYY-MM-DD --end YYYY-MM-DD --data-dir data/data
python -m hst labeling seed
```

Snapshot creation requires at least 800 English headlines spanning at least two ISO weeks and
samples at most 1,000, balanced round-robin across day/source groups. The tool preserves the full
headline records. Seeding uses the cosine baseline and stores blocking candidates for later pair
export.

If `labeling seed` fails while importing `torchvision` with an operator error, the installed
PyTorch and torchvision builds are incompatible. This workflow embeds text only and does not
need torchvision. Use a project virtual environment and remove the optional package there:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pip uninstall -y torchvision
python -m hst labeling seed
```

Do not uninstall torchvision from a shared Python environment if other projects need it.

## Annotate

Start a local static server from the repository root:

```powershell
python -m http.server 8000
```

Open `http://localhost:8000/tools/label/`, load `eval/gold/headlines_snapshot.jsonl` and
`eval/gold/stories_seed.jsonl`, then annotate. The story list is shuffled and scores are hidden.
Use **Search story headlines** to filter the current-story list and **Search target stories** to
filter possible destinations independently. Both search all headlines in each story
case-insensitively, and show match counts as you type. Use the keyboard shortcuts shown in the
page. Mark each group **Reviewed** after checking its headlines; the progress bar counts both
reviewed stories and the headlines they contain. Older label files without review status start as
needing review. Membership or flag edits clear the reviewed status for affected groups. Use the
story overview to scan groups, filter by review status or flags, and jump directly to a group.
Undo/redo buttons and Ctrl+Z/Ctrl+Y revert the last 50 story edits in the current page session.
Export your work to `eval/gold/stories.jsonl`; import that file to resume on another browser.

After story labels are complete:

```powershell
python -m hst labeling export
python -m hst eval blocking-recall
```

## Agreement check

Wait 3-7 days after completing story labels before relabeling:

```powershell
python -m hst labeling agreement-sample
```

In the UI, switch to Pair agreement mode, load
`eval/gold/agreement_relabel.jsonl`, relabel without looking at the original pair labels, then
export the completed file to the same path. Finally run:

```powershell
python -m hst eval agreement
```

The agreement command writes the bootstrap summary to `metrics.json` and disagreements to
`disagreements.csv`. Ambiguous relabels are reported but omitted from kappa and raw agreement.

To repeat the agreement check with a fresh sample while preserving the original results, exclude
the first relabel file and write the new sample separately:

```powershell
python -m hst labeling agreement-sample `
  --seed 20261130 `
  --exclude eval/gold/agreement_relabel.jsonl `
  --output eval/gold/agreement_relabel_round2.jsonl
```

In Pair agreement mode, load `agreement_relabel_round2.jsonl` and label without opening the
original relabel or disagreement files. Export the completed relabels; the UI preserves the
loaded filename, so save/replace `eval/gold/agreement_relabel_round2.jsonl`. Then evaluate into
separate files so the first round's results remain intact:

```powershell
python -m hst eval agreement `
  --relabels eval/gold/agreement_relabel_round2.jsonl `
  --metrics eval/gold/metrics_round2.json `
  --disagreements-csv eval/gold/disagreements_round2.csv
```

## Phase 4 fixed splits

After story labels and pairs are finalized, create the fixed group and temporal splits once:

```powershell
python -m hst eval splits --mode phase4 --output eval/gold/splits.json
```

This writes a seeded 60/20/20 train/validation/test assignment by story, plus a temporal
holdout using the latest ISO week in the snapshot. Stories spanning the temporal cutoff and
pairs crossing split boundaries are excluded to prevent story leakage. If needed, pass
`--cutoff YYYY-MM-DD` to set the final training date explicitly. Review and commit the resulting
file before model evaluation; do not regenerate it after comparing model results.

## Gold label review

`eval/gold/label_review.jsonl` is a blind list of gold pairs to recheck, built by
`scripts/build_label_review.py`. In Pair agreement mode, load
`eval/gold/headlines_snapshot.jsonl` and then the review file. Label every pair, then export and
save over `eval/gold/label_review.jsonl`. Do not open `label_review_key.jsonl` until you finish: it
holds the current labels and the reason each pair was picked.
If you stop partway, reload only the snapshot: your labels come back, but loading the review file again
clears them.
