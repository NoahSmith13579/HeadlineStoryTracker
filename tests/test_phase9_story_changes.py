import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).parents[1] / "scripts" / "apply_story_changes.py"
SPEC = importlib.util.spec_from_file_location("apply_story_changes", PATH)
script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(script)


def story(name, *headlines):
    return {
        "story_id": name,
        "headline_ids": list(headlines),
        "ambiguous": False,
        "roundup": False,
        "reviewed": True,
    }


def change(number, action, stories, headlines="", decision="yes"):
    return {
        "change": str(number),
        "decision": decision,
        "action": action,
        "story_ids": stories,
        "headline_ids": headlines,
    }


STORIES = [story("A", "a1", "a2", "a3"), story("B", "b1"), story("C", "c1"), story("D", "d1")]


def test_chained_merges_splits_and_roundups():
    result = script.apply_changes(
        STORIES,
        [
            change(1, "merge stories", "A B"),
            change(2, "merge stories", "B C"),
            change(3, "split headline out and mark as roundup", "A", "a3"),
            change(4, "merge stories", "A D", decision="no"),
        ],
    )
    groups = {tuple(row["headline_ids"]): row for row in result}
    assert set(groups) == {("a1", "a2", "b1", "c1"), ("a3",), ("d1",)}
    assert groups[("a1", "a2", "b1", "c1")]["story_id"] == "A"
    assert groups[("a3",)]["roundup"] is True
    assert groups[("d1",)]["reviewed"] is True
    assert groups[("a1", "a2", "b1", "c1")]["reviewed"] is False
    assert STORIES[0]["headline_ids"] == ["a1", "a2", "a3"]


def test_split_works_when_the_story_id_came_from_that_headline():
    name = script.story_id(["x1"])
    result = script.apply_changes(
        [story(name, "x1", "x2")], [change(1, "split headline out", name, "x1")]
    )
    assert sorted(row["headline_ids"] for row in result) == [["x1"], ["x2"]]
    assert len({row["story_id"] for row in result}) == 2


def test_every_change_needs_a_decision():
    with pytest.raises(ValueError, match="without a yes or no"):
        script.apply_changes(STORIES, [change(1, "merge stories", "A B", decision="")])
