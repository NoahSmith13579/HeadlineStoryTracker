import json
import re
from datetime import UTC, datetime
from pathlib import Path

from hst.eval.run_eval import error_taxonomy
from hst.health import write_health
from hst.publish import publish
from hst.schemas import SourceConfig

SITE = Path(__file__).parents[1] / "site"
METRICS = Path(__file__).parents[1] / "eval" / "gold" / "metrics.json"


def _published_values(node):
    if isinstance(node, dict):
        node = list(node.values())
    if isinstance(node, list):
        for item in node:
            yield from _published_values(item)
    elif isinstance(node, float) and 0 < abs(node) < 1:
        yield abs(node)


def test_site_has_no_hard_coded_metric_values():
    values = set(_published_values(json.loads(METRICS.read_text(encoding="utf-8"))))
    forbidden = {f"{value:.{digits}f}" for value in values for digits in (2, 3, 4)}
    forbidden |= {f"{value * 100:.1f}%" for value in values}
    pages = [path for path in SITE.iterdir() if path.suffix in {".html", ".js"}]
    assert {"index.html", "model.html", "model.js"} <= {path.name for path in pages}
    for path in pages:
        text = path.read_text(encoding="utf-8")
        assert not forbidden & set(re.findall(r"\d+\.\d+%?", text)), path.name
        # No decimal fraction at all: layout uses integers, and results come from JSON.
        assert not re.findall(r"\b0?\.\d{2,}\b", text), path.name


def _publish(tmp_path, metrics_path, sources=None):
    write_health(
        tmp_path / "data" / "state" / "health.json", generated_at="2026-12-28T00:00:00Z",
        duration_s=1.0, n_new_headlines=1, feeds=[], quality={}, clustering={},
    )
    (tmp_path / "data" / "headlines").mkdir()
    now = datetime.now(UTC).isoformat()
    rows = [
        {"id": name, "source_id": "s", "title_clean": name, "published_at": now,
         "first_seen_at": seen}
        for name, seen in (("new", now), ("old", "2026-01-01T00:00:00Z"))
    ]
    (tmp_path / "data" / "headlines" / "day.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    publish(
        tmp_path / "data", tmp_path / "site", [], [], None,
        metrics_path=metrics_path, source_configs=sources,
    )
    return tmp_path / "site" / "data"


def test_publish_copies_metrics_and_counts_recent_headlines(tmp_path):
    source = tmp_path / "metrics.json"
    source.write_text('{"agreement": {"n": 3}}', encoding="utf-8")
    output = _publish(tmp_path, source)
    assert json.loads((output / "metrics.json").read_text()) == {"agreement": {"n": 3}}
    assert json.loads((output / "health.json").read_text())["run"]["n_headlines_last_24h"] == 1


def test_publish_succeeds_without_a_metrics_file(tmp_path):
    output = _publish(tmp_path, tmp_path / "missing.json")
    assert (output / "health.json").exists() and not (output / "metrics.json").exists()


def test_publish_lists_enabled_sources_with_their_category(tmp_path):
    sources = [
        SourceConfig(
            id=name, name=name.upper(), feed_url="https://example.com/rss", region="us",
            category="national", is_wire=False, language="en", tos_note="", tos_checked=True,
            enabled=enabled,
        )
        for name, enabled in (("on", True), ("off", False))
    ]
    output = _publish(tmp_path, None, sources)
    assert json.loads((output / "sources.json").read_text()) == {
        "sources": [{"id": "on", "name": "ON", "category": "national"}]
    }


def test_error_taxonomy_counts_causes_and_keeps_blank_ones_separate(tmp_path):
    path = tmp_path / "errors.csv"
    path.write_text(
        "error_type,cause\nfalse_positive,Other\nfalse_negative,Other\nfalse_positive,\n",
        encoding="utf-8",
    )
    report = error_taxonomy(path, model_version="m")
    assert (report["n"], report["n_unreviewed"]) == (3, 1)
    assert report["causes"] == [
        {"cause": "Other", "false_positive": 1, "false_negative": 1, "n": 2}
    ]
