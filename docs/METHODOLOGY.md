# Methodology

This explains how the tracker works and how it is tested. Results are in the [README](../README.md) and on the [Model page](https://noahsmith13579.github.io/HeadlineStoryTracker/model.html). Settings are in [config/settings.yaml](../config/settings.yaml), and the reasons for each choice are in the [decision log](DECISIONS.md).

## The pipeline

1. **Collect.** Read each RSS feed. Clean the title, remove tracking parameters from the URL, detect the language, and link repeated titles to the earliest copy. A failed feed is recorded and skipped.
2. **Embed.** Turn each English title from the last 72 hours into a vector with `all-MiniLM-L6-v2`.
3. **Find candidates.** Pair each headline with its 15 most similar headlines published within 72 hours. Only these pairs are scored.
4. **Score.** Rate how likely each pair is to be the same story.
5. **Group.** Apply average-linkage clustering within each connected set of candidates. A pair that was never a candidate counts as unrelated.
6. **Track.** Match new groups to existing stories by how many headlines they share, so a story keeps its ID as it grows, merges, or splits.
7. **Publish.** Write JSON files for the static site.

## Scoring methods

**Cosine similarity** between title embeddings runs the live site. It needs no training.

**LightGBM** uses 25 features that give the same result whichever headline comes first. They cover two embedding models, word overlap, named entities, numbers, timing, and source. Parameters are chosen by grouped cross-validation, which keeps each story in one fold.

**The cross-encoder** reads both titles together. To combine it with LightGBM without leakage, each training pair is scored by a version that never saw either headline's story.

LightGBM and the cross-encoder are calibrated with isotonic regression on the validation stories.

LightGBM and cosine use separate clustering thresholds because their scores are on different scales. `tau_gbm` is tuned on validation stories. `tau_cluster` is the live cosine threshold.

## Safeguards in production

- LightGBM was evaluated offline. The pipeline can also run it in the background and compare its groups with the live ones, but that needs the unpublished headline titles, so this repository skips it.
- If a model fails to load or takes too long, the run falls back to cosine and says so on the site.
- Only the project owner can change the live model, through one setting.

## Evaluation

### Splits

The main split assigns whole stories to training, validation, and test sets. Pairs that cross sets are dropped. A second split trains on earlier weeks and tests on the final week. Word statistics, source statistics, calibration, and thresholds never use test stories.

The splits were redrawn after a label review in December 2026. Earlier versions of the data were scored repeatedly during development, so the test split is not an untouched final exam. The weekly live audit, which has since stopped, provided fresh data.

### Measures

- **PR-AUC** measures how well a method ranks same-story pairs above others. It is computed on raw scores, because calibration creates ties that lower it. The calibrated value is reported too.
- **B-cubed F1** measures the finished groups, averaged over headlines.
- **ARI** compares finished groups pair by pair, adjusted for chance.
- **Calibration error** is the average gap between predicted and observed match rates.

### Intervals

Intervals are 95% ranges from resampling whole stories, since pairs that share a story are not independent. For groups, stories joined by a wrong merge are resampled together so the mistake is not lost. Comparisons between two methods resample the same stories for both. The live audit uses Wilson intervals, because resampling a small sample with no errors would wrongly suggest certainty.

### Live audit

While weekly labeling ran, a workflow picked random candidate pairs and pairs the learned model was unsure about each week, and the owner labeled both. Accuracy uses only the random pairs. A pair counts as grouped when the live method puts both headlines in the same story. Pairs the candidate search never proposed are not covered.

### Drift and learning curves

The drift test trains on earlier weeks and scores later ones, with cosine on the same pairs for comparison. The learning curve retrains on growing shares of the stories, chosen at random or by uncertainty.

## Reproducibility

One random seed is used throughout, and dependencies are pinned. Fresh installs on Windows with Python 3.12 and 3.14 reproduced every rebuilt metric exactly. Results from Linux with Python 3.11 were within 0.0002 wherever they could be compared. The [README](../README.md#12-reproducing-it) gives the commands and the tolerance. Rebuilding needs the headline titles, which are not published.
