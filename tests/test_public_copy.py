import csv
import json
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_label_files_carry_no_headline_text():
    for name in ("eval/errors.csv", "eval/gold/story_changes.csv"):
        with (ROOT / name).open(encoding="utf-8-sig", newline="") as stream:
            columns = csv.DictReader(stream).fieldnames
        assert not [column for column in columns if "title" in column or "headlines_" in column]
    cases = json.loads((ROOT / "docs/figures/chaining_cases.json").read_text(encoding="utf-8"))
    assert all("title" not in headline for case in cases for headline in case["headlines"])
