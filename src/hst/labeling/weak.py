"""Weak-positive label generation for training only."""

from __future__ import annotations

import re
import unicodedata
from datetime import UTC, datetime
from typing import Any

from hst.schemas import make_pair_id


def normalize_weak_title(title: str) -> str:
    text = unicodedata.normalize("NFKC", title).lower()
    text = re.sub(r"\b(reuters|ap|associated press|bloomberg|afp)\b", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def weak_positive_pairs(
    headlines: list[dict[str, Any]],
    *,
    labeled_at: datetime | None = None,
) -> list[dict[str, Any]]:
    """Return exact-title and in-snapshot syndication positives for training only."""
    timestamp = labeled_at or datetime.now(UTC)
    if timestamp.tzinfo is None:
        raise ValueError("labeled_at must include a timezone")
    timestamp_text = timestamp.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")

    ids = [str(headline["id"]) for headline in headlines]
    if len(ids) != len(set(ids)):
        raise ValueError("headline IDs must be unique")
    known_ids = set(ids)
    by_title: dict[str, list[dict[str, Any]]] = {}
    for headline in headlines:
        title = normalize_weak_title(
            str(headline.get("title_clean") or headline.get("title_raw") or "")
        )
        if title:
            by_title.setdefault(title, []).append(headline)

    candidates: set[tuple[str, str]] = set()
    for members in by_title.values():
        for index, first in enumerate(members):
            for second in members[index + 1:]:
                first_source = str(first.get("source_id") or "")
                second_source = str(second.get("source_id") or "")
                if first_source and second_source and first_source != second_source:
                    candidates.add(tuple(sorted((str(first["id"]), str(second["id"])))))
    for headline in headlines:
        headline_id = str(headline["id"])
        dup_of = headline.get("dup_of")
        if dup_of is not None and str(dup_of) in known_ids:
            candidates.add(tuple(sorted((headline_id, str(dup_of)))))

    rows = []
    for a_id, b_id in sorted(candidates):
        rows.append({
            "pair_id": make_pair_id(a_id, b_id),
            "a_id": a_id,
            "b_id": b_id,
            "label": 1,
            "ambiguous": False,
            "label_source": "weak",
            "round": 1,
            "labeled_at": timestamp_text,
        })
    return rows


generate_weak_pairs = weak_positive_pairs
generate_weak_positives = weak_positive_pairs
