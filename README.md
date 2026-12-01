# Headline Story Tracker

An auditable static news story tracker. The live cosine-baseline pipeline, gold-data labeling,
pair evaluation, and Phase 5 clustering/replay tooling are implemented. Phase 6 begins with the
owner-run Colab training gate.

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
