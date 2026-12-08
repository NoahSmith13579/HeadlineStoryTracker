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
    """Return high-precision weak positives for training, never test evaluation."""
    timestamp = labeled_at or datetime.now(UTC)
    if timestamp.tzinfo is None:
        raise ValueError("labeled_at must include a timezone")
    timestamp_text = timestamp.astimezone(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")

    by_title: dict[str, list[dict[str, Any]]] = {}
    by_slug: dict[str, list[dict[str, Any]]] = {}
    syndication_ids: set[str] = set()
    for headline in headlines:
        title = normalize_weak_title(
            str(headline.get("title_clean") or headline.get("title_raw") or "")
        )
        if title:
            by_title.setdefault(title, []).append(headline)
        url = str(headline.get("url_canonical") or headline.get("url") or "")
        slug = re.sub(
            r"[^a-z0-9]+",
            "-",
            url.lower().split("?")[0].rstrip("/").split("/")[-1],
        ).strip("-")
        if slug:
            by_slug.setdefault(slug, []).append(headline)
        if headline.get("dup_of") is not None:
            syndication_ids.add(str(headline["id"]))

    candidates: set[tuple[str, str]] = set()
    for groups in (by_title, by_slug):
        for members in groups.values():
            ids = sorted({str(member["id"]) for member in members})
            for index, a_id in enumerate(ids):
                for b_id in ids[index + 1:]:
                    candidates.add((a_id, b_id))
    for headline in headlines:
        headline_id = str(headline["id"])
        dup_of = headline.get("dup_of")
        if dup_of is not None:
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
