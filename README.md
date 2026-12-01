# Headline Story Tracker

An auditable static news story tracker. The live cosine-baseline pipeline, gold-data labeling,
pair evaluation, and Phase 5 clustering/replay tooling are implemented. Phase 6 local training
and stacking tools are implemented; model training and release publication remain owner-run.

## Local setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m hst --help
pytest
ruff check .
```

## Development

The implementation is staged according to `Headline Story Tracker Agent Implementation Spec.md`.
For snapshot generation and the local annotation UI, follow [the labeling guide](tools/label/README.md)
and edit [the annotation guide](eval/gold/ANNOTATION_GUIDE.md) before labeling.

## Cluster evaluation and replay

Run the Phase 5 comparison and validation-only `tau_cluster` tuning with:

```powershell
python -m hst eval cluster
```

Replay stored history hourly with a selected method, writing outputs to a scratch directory:

```powershell
python -m hst replay --start 2026-11-17T00:00:00Z --end 2026-11-30T23:00:00Z --method lightgbm
```

## Phase 6 cross-encoder

Training runs locally; no notebook or Colab account is required. Install project dependencies
in a Python 3.11 environment, then run:

```powershell
python -m hst train-cross-encoder --device auto --output scratch/cross_encoder_oof_complete
```

The command selects CUDA when available and falls back to CPU otherwise. It trains three seeds,
selects by fixed validation average precision, generates complete leakage-safe grouped OOF scores,
and writes model files, a model card, and scores under
`scratch/cross_encoder_oof_complete/`. It trains one exclusion model for each distinct one-fold
or two-fold endpoint combination (up to 15 models for
five folds), ensuring both endpoint stories are excluded from the scorer's training data. The notebook
[train_cross_encoder.ipynb](notebooks/train_cross_encoder.ipynb) is an optional launcher for
the same CLI, not a separate training implementation. The one-logit BCE output is converted
through sigmoid before it is saved or passed to the stack.

Adjust compute settings with `--seeds`, `--folds`, `--epochs`, `--batch-size`, `--patience`,
and `--device`. CPU training is supported but can be substantially slower.

Weights are release assets only. Publish a trained model directory with:

```bash
bash scripts/publish_model.sh v1-model-cross-encoder ./models/cross_encoder_final
```

First benchmark FP32 and dynamic-int8 CPU inference and score the group-validation and
group-test candidate pairs. Run this in the environment containing PyTorch and
sentence-transformers:

```powershell
.\.venv\Scripts\python.exe -m hst phase6-benchmark
```

Then train and evaluate the LightGBM stack using complete grouped OOF scores. This fits
calibration and cluster thresholds on group validation, then evaluates both pair and cluster
metrics on the fixed group-test split:

```powershell
python -m hst eval stack
```

The benchmark writes CPU latency, int8 quality comparisons, and candidate scores under
`scratch/cross_encoder_oof_complete/stack/`. The stack evaluation also requires the complete
OOF output and Phase 4 embedding caches; it writes the models and calibrators under that
directory, and records group-test metrics in `eval/gold/metrics.json` and
`models/model_card.json`.
