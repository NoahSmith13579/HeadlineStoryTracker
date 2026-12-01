# Headline Story Tracker

An auditable static news story tracker. The live cosine-baseline pipeline and Phase 3 gold-data,
labeling, and evaluation tooling are implemented. The owner annotation gate is pending.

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
