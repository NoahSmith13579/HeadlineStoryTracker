import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "render_readme_tables", ROOT / "scripts" / "render_readme_tables.py"
)
tables = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tables)


@pytest.mark.parametrize("name", tables.DOCUMENTS)
def test_generated_tables_match_the_committed_results(name):
    metrics = json.loads((ROOT / "eval/gold/metrics.json").read_text(encoding="utf-8"))
    text = (ROOT / name).read_text(encoding="utf-8")
    assert "<!-- table:" in text
    assert tables.render(text, metrics) == text, "run python scripts/render_readme_tables.py"


def test_render_replaces_old_content_and_rejects_unknown_tables(monkeypatch):
    monkeypatch.setitem(tables.TABLES, "demo", lambda metrics: str(metrics["value"]))
    text = "a\n<!-- table:demo -->\nold\n<!-- /table:demo -->\nb"
    assert tables.render(text, {"value": 7}) == text.replace("old", "7")
    with pytest.raises(ValueError, match="unknown table"):
        tables.render("<!-- table:nope -->\n<!-- /table:nope -->", {})
