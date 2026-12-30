# Headline Story Tracker

**Live site: [noahsmith13579.github.io/HeadlineStoryTracker](https://noahsmith13579.github.io/HeadlineStoryTracker/)** · [Model performance](https://noahsmith13579.github.io/HeadlineStoryTracker/model.html) · [Methodology](docs/METHODOLOGY.md) · [Datasheet](docs/DATASHEET.md)

This project groups news headlines from RSS feeds into stories, follows each story over time, and publishes the result as a static website. It has no server: GitHub Actions does the work and GitHub Pages hosts the site.

Square brackets in the tables hold 95% intervals. Every table is generated from committed result files by `scripts/render_readme_tables.py`.

## 1. Summary

**Question.** Can a learned model decide whether two headlines cover the same event better than plain embedding similarity can?

**Answer so far.** Not clearly. LightGBM, a cross-encoder, and embedding similarity score about the same at ranking held-out pairs, and their intervals overlap at grouping headlines into stories. The live site therefore uses embedding similarity. The labels also started from that method's own groups, which probably favors it (see [Limitations](#10-limitations)).

I built this to show my ability to use machine learning to answer real-world questions and create useful products. An important skill is to know when to use machine learning over simple algorithms. In this case, I would recommend sticking with cosine similarity over a more complex machine learning model.

## 2. What counts as the same story

Two headlines belong to the same story only if they report the same specific event or development. Follow-ups to an event stay with it. Two events of the same kind are different stories. The full rules are in the [annotation guide](eval/gold/ANNOTATION_GUIDE.md).

| Headline A | Headline B | Same story? |
| --- | --- | --- |
| A congressman resigns after an ethics report | House panel finds misconduct and the same congressman steps down | Yes |
| Ukraine confirms striking two Russian ships off Libya | Drones hit a Russian warship at a Libyan naval base | Yes |
| Russian attack kills people near Kyiv | New estimate of Russian deaths in the war | No, same war but different news |
| Italy warns Zelenskyy over the ship attack | Zelenskyy warns of an attack on the power grid | No, same person but different news |

These examples are paraphrased from real headlines.

Certain pairs of headlines were difficult to separate, such as those covering the 2026 Nvidia scandal. I kept headlines about Huang's return and the corruption claims around it in one story, and left background on the original scandal separate.

## 3. How the system works

```mermaid
flowchart LR
  A[RSS feeds] --> B[Clean and store headlines]
  B --> C[Embed titles]
  C --> D[Find candidate pairs]
  D --> E[Score pairs]
  E --> F[Group into stories]
  F --> G[Match to earlier stories]
  G --> H[Static site]
```

A scheduled GitHub Actions workflow runs the whole chain. Headlines and story history live on the repository's `data` branch. The live site uses embedding similarity only. The learned model was evaluated offline: scoring live headlines with it needs the labeled headline titles, which are not published.

## 4. Data

The feeds are listed in [config/sources.yaml](config/sources.yaml). Only headlines and feed metadata are stored. Article pages are never fetched.

| Problem | What the pipeline does |
| --- | --- |
| A feed is down | Records it in the health report and continues with the others |
| Missing publish time | Uses the time the headline was first seen and marks it |
| The same article under several URLs | Removes tracking parameters before creating the headline ID |
| The same title from several feeds | Links the later copies to the earliest one |
| Outlet names and "LIVE" or "WATCH" tags in titles | Strips them before comparing titles |


I chose the feeds by searching for popular news sites. After reviewing their terms, I turned off those that appeared to restrict this use.

## 5. Labels

I labeled the gold set by editing story groups in a [local tool](tools/label/README.md). The [datasheet](docs/DATASHEET.md) covers its size, sources, and known problems.

<!-- table:label_quality -->
| Check | Result | n |
| --- | --- | --- |
| Relabeling agreement | 0.760 [0.680, 0.840] | 100 |
| Relabeling agreement, Cohen's kappa | 0.332 [0.145, 0.523] | 100 |
| Same-story pairs found by the candidate search | 0.756 [0.650, 0.918] | 854 |
| Precision of automatic weak labels | 0.021 [0.004, 0.111] | 47 |
<!-- /table:label_quality -->

The relabeling sample favors hard pairs, and agreement was measured on the original labels, before a later review corrected some of them. Other relabeling rounds, scored against a still earlier version, agreed less.

That review rechecked 93 pairs with the current labels hidden. Models had picked most of them because the label looked wrong. It showed that the first labels had missed many real matches, so the stories were corrected and every result here was rebuilt. The [approved changes](eval/gold/story_changes.csv) are listed in the repository. The weak labels came from simple rules such as matching URL slugs. They were almost always wrong, so they are not used for training.

The labeling was difficult and subject to interpretation of what was the same topic or story. The result is low scores for Cohen's kappa, as I would mark them differently when rechecking them. The coding agent listed pairs where the models disagreed with my labels, plus some random ones, and I rechecked them without seeing my earlier answers.

## 6. Methods

- **Embedding similarity (live):** cosine similarity between MiniLM title embeddings.
- **LightGBM:** gradient-boosted trees over 25 pair features covering embeddings, word overlap, names, numbers, timing, and source.
- **Cross-encoder:** a small transformer that reads both headlines together. It was trained offline and is not used live.
- **Combined model:** LightGBM with the cross-encoder score as an extra feature.

Average-linkage clustering turns pair scores into stories. See [the methodology](docs/METHODOLOGY.md) for details.

## 7. How it was evaluated

- Test stories never appear in training. Splits are made by story, not by pair.
- A second test holds out the final week of labels, to check the models on later news.
- Thresholds and calibration are set on validation stories only.
- Intervals come from resampling whole stories, because pairs from one story are not independent.
- The splits were redrawn when the labels were revised, so these scores are not comparable with earlier ones. Models were also tuned and compared on earlier versions of this data during development. Treat small differences on it with caution.

## 8. Results

**Ranking pairs, held-out stories.** PR-AUC is computed on raw scores.

<!-- table:pair_results -->
| Method | PR-AUC | Difference from cosine | PR-AUC after calibration |
| --- | --- | --- | --- |
| Cosine similarity (live) | 0.967 [0.906, 0.991] | n/a | n/a |
| TF-IDF | 0.923 [0.803, 0.978] | n/a | n/a |
| Logistic regression | 0.958 [0.905, 0.988] | n/a | n/a |
| LightGBM | 0.962 [0.916, 0.988] | -0.005 [-0.022, +0.030] | 0.946 [0.894, 0.985] |
| Cross-encoder | 0.967 [0.895, 0.996] | +0.000 [-0.043, +0.037] | 0.949 [0.852, 0.993] |
| LightGBM + cross-encoder | 0.964 [0.909, 0.990] | -0.003 [-0.024, +0.031] | 0.944 [0.878, 0.985] |
<!-- /table:pair_results -->

Calibration merges many scores into a few levels, and the resulting ties lower PR-AUC. The last column shows that effect. The choice to lead with raw scores was made after seeing the test results, so both are reported.

**Grouping headlines into stories, held-out stories.**

<!-- table:cluster_results -->
| Method | B-cubed F1 | ARI |
| --- | --- | --- |
| Cosine, average linkage (live) | 0.931 [0.883, 0.973] | 0.664 [0.597, 0.851] |
| LightGBM, average linkage | 0.939 [0.889, 0.980] | 0.686 [0.604, 0.892] |
| LightGBM, single linkage | 0.862 [0.789, 0.940] | 0.471 [0.226, 0.722] |
| Cross-encoder, average linkage | 0.915 [0.871, 0.962] | 0.669 [0.588, 0.827] |
| LightGBM + cross-encoder, average linkage | 0.926 [0.883, 0.964] | 0.690 [0.606, 0.856] |
| Near-exact titles | 0.881 [0.841, 0.927] | 0.633 [0.517, 0.768] |
| HDBSCAN | 0.888 [0.849, 0.926] | 0.628 [0.529, 0.758] |
| TF-IDF, average linkage | 0.899 [0.852, 0.946] | 0.582 [0.507, 0.706] |
<!-- /table:cluster_results -->

Single linkage chains loosely related headlines into large groups, which is why average linkage is used. [Real examples](docs/figures/chaining_cases.json) are saved in the repository, by headline ID only.

**Feature group ablation.** Each row retrains LightGBM without one group of features. A negative number means the model got worse without the group.

<!-- table:ablations -->
| Feature group removed | Change in PR-AUC |
| --- | --- |
| Embeddings | -0.060 [-0.162, -0.016] |
| Word overlap | -0.013 [-0.032, +0.004] |
| Timing | -0.003 [-0.009, +0.006] |
| Names | -0.002 [-0.008, +0.003] |
| Numbers | -0.001 [-0.004, +0.002] |
| Source | +0.012 [-0.004, +0.028] |
<!-- /table:ablations -->

**Calibration.** The error is the average gap between predicted and observed match rates, so lower is better. Calibration was meant to reduce it and instead increased it on both test sets.

<!-- table:calibration -->
| Test set | Calibration error before | Calibration error after |
| --- | --- | --- |
| Held-out stories | 0.052 | 0.063 |
| Final week | 0.025 | 0.094 |
<!-- /table:calibration -->

**Mistakes made by LightGBM,** sorted by hand into likely causes.

<!-- table:errors -->
| Cause | Wrongly matched | Missed match |
| --- | --- | --- |
| Other | 22 | 0 |
| Same Topic, Different Event | 20 | 2 |
| Evolving Story | 0 | 4 |
| Opinion Piece | 0 | 2 |
<!-- /table:errors -->

The "Same Topic" errors would appear when two headlines were semantically similar but described different events. For example, it matched different headlines about the Trump–Xi–Putin summit, such as one on the summit itself and one on Trump falling asleep during a speech.

The "Evolving Story" errors would mark headlines about the same story as different, because the words used would be very different as the story progressed. This included an example of Ukraine delivering a strike to a ship in Libya. It would mark the sailors evacuating the ship and Ukraine taking credit for the strike as different stories despite them covering the same story at different points.

## 9. Running it over time

**Live audit.** In two weeks of December 2026, random samples of recent candidate pairs were labeled and compared with the stories the live method built. Recall covered only pairs the candidate search proposed. The weekly labeling has since stopped.

<!-- table:live_audit -->
| Week | Random pairs | Precision | Recall |
| --- | --- | --- | --- |
| 2026-W51 | 40 | 1.000 [0.646, 1.000] | 0.700 [0.397, 0.892] |
| 2026-W52 | 19 | 1.000 [0.510, 1.000] | 0.800 [0.376, 0.964] |
| All weeks | 59 | 1.000 [0.741, 1.000] | 0.733 [0.480, 0.891] |
<!-- /table:live_audit -->

**Drift.** Does the model hold up on later weeks? PR-AUC for LightGBM trained on earlier weeks and tested on a later one, with cosine as the reference. Compare methods within a week, because some weeks are easier than others.

<!-- table:drift -->
| Week | Cosine | Trained on the first week only | Retrained every week |
| --- | --- | --- | --- |
| 2026-W47 | 0.876 [0.720, 0.946] | n/a | n/a |
| 2026-W48 | 0.883 [0.807, 0.973] | 0.642 [0.493, 0.824] | 0.642 [0.493, 0.824] |
| 2026-W49 | 0.997 [0.990, 1.000] | 0.957 [0.767, 1.000] | 0.994 [0.910, 1.000] |
<!-- /table:drift -->

**More labels.** PR-AUC as the training set grows. The brackets span five repeated splits.

<!-- table:learning_curve -->
| Share of training stories | Random stories | Most uncertain first |
| --- | --- | --- |
| 10% | 0.816 [0.589, 0.932] | 0.816 [0.589, 0.932] |
| 25% | 0.813 [0.734, 0.952] | 0.845 [0.763, 0.950] |
| 50% | 0.863 [0.797, 0.961] | 0.886 [0.842, 0.951] |
| 100% | 0.893 [0.865, 0.961] | 0.893 [0.865, 0.961] |
<!-- /table:learning_curve -->

## 10. Limitations

- **The labels favor the live method.** Labeling started from groups made by cosine similarity, and most were left unchanged. A model that disagrees with cosine can be marked wrong when it is right.
- **Some labels are probably still wrong.** Only 93 pairs were rechecked. Models chose most of them, so the corrections probably raise the models' scores, including cosine's.
- **One person labeled everything,** and repeat labeling shows only modest agreement on hard pairs.
- **The candidate search misses real matches.** No model can recover a pair it is never shown.
- **The data is narrow:** English headlines from a fixed list of feeds over a few weeks.
- **The tracker groups coverage.** It does not judge whether a report is true or fair.

## 11. Next steps

With more data, I will implement Phase 10 of the project and add story growth prediction to show how the system thinks a story will progress over time using that previous data.

## 12. Reproducing it

You need Python 3.11, 3.12, 3.13, or 3.14. These commands are for Windows PowerShell. Change `-3.12` to the version you have.

```powershell
git clone https://github.com/NoahSmith13579/HeadlineStoryTracker.git
cd HeadlineStoryTracker
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
pytest
```

**What you can check here.** The labeled headlines belong to their publishers, so their titles and URLs are not published. The labels, splits, model, and result files are. Without the titles you can run the tests, regenerate the tables with `python scripts/render_readme_tables.py`, and run the live pipeline, but you cannot rebuild the metrics.

The commands below are kept as a record of how the results were made. They need `eval/gold/headlines_snapshot.jsonl` and the weekly snapshots, which only the author has.

**Rebuild the main results.** Run these in order. The first run downloads the embedding models.

```powershell
python -m hst eval pair          # trains LightGBM; rewrites models/ and eval/errors.csv
python -m hst eval cluster       # sets the LightGBM clustering threshold
python -m hst eval live-audit
python -m hst eval errors
python scripts/render_readme_tables.py
```

**Rebuild the supporting results.** Run `eval drift` before `eval temporal-drift`.

```powershell
python -m hst eval agreement --pairs eval/gold/agreement_original_labels.jsonl
python -m hst eval blocking-recall
python -m hst eval learning-curve
python -m hst eval drift
python -m hst eval temporal-drift
python -m hst eval weak-ablation
```

On a recent Windows desktop, both sets together take about five minutes.

**How closely it should match.** With the titles, expect every metric to be within 0.001 of the committed value. Clean clones that included them on Windows with Python 3.12 and 3.14 matched exactly. On Linux with Python 3.11, before the labels were revised, the pair, learning-curve, and drift results matched to within 0.0002; clustering has not been compared there. Two sections are not rebuilt by these commands: the cross-encoder results, covered next, and the weak-label audit, which summarizes `eval/gold/weak_audit_50_labeled.jsonl`.

`eval pair` rewrites the model card, so the combined-model section is missing from it until `eval stack` runs. That step needs cross-encoder scores, which are not in the repository. Create them first; this is slow without a GPU, and using one on Windows needs a CUDA build of PyTorch:

```powershell
python -m hst train-cross-encoder --device auto --output scratch/cross_encoder_oof_complete
python -m hst phase6-benchmark
python -m hst eval stack
```

**View the site locally.** Fetch the published data, then open http://localhost:8000.

```powershell
New-Item -ItemType Directory -Force site/data | Out-Null
foreach ($name in "stories", "health", "metrics", "sources") {
  Invoke-WebRequest "https://noahsmith13579.github.io/HeadlineStoryTracker/data/$name.json" -OutFile "site/data/$name.json"
}
python -m http.server 8000 --directory site
```

**What is included:** code, labels, splits, results, and the small LightGBM model. Headline titles and URLs, embeddings, and cross-encoder weights are not included.

The weekly labeling routine that was used is described in [docs/PHASE8_WEEKLY.md](docs/PHASE8_WEEKLY.md), and design decisions are logged in [docs/DECISIONS.md](docs/DECISIONS.md).

## License

- **Code, site, and the LightGBM model:** [MIT](LICENSE).
- **Labels, splits, and documentation:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit NoahSmith13579 and link to this repository.
- **Headlines and URLs:** not covered by either license. They belong to their publishers. The labeled set is published without them; the live site shows recent headlines with links.
