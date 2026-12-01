"""Symmetric pair features for classical same-story models."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

FEATURE_NAMES = [
    "minilm_cosine",
    "secondary_embedding_cosine",
    "tfidf_cosine",
    "char_trigram_jaccard",
    "shared_token_count",
    "shared_token_ratio",
    "length_ratio",
    "title_length_delta",
    "person_overlap",
    "org_overlap",
    "gpe_overlap",
    "loc_overlap",
    "entity_jaccard",
    "entity_only_count",
    "main_entity_overlap",
    "entity_count_delta",
    "number_set_overlap",
    "number_conflict",
    "absolute_hours_apart",
    "same_utc_day",
    "same_outlet",
    "both_wire",
    "one_wire",
    "source_pair_prior",
    "number_count_delta",
]

FEATURE_GROUPS = {
    "semantic": ("minilm_cosine", "secondary_embedding_cosine"),
    "lexical": (
        "tfidf_cosine",
        "char_trigram_jaccard",
        "shared_token_count",
        "shared_token_ratio",
        "length_ratio",
        "title_length_delta",
    ),
    "entities": (
        "person_overlap",
        "org_overlap",
        "gpe_overlap",
        "loc_overlap",
        "entity_jaccard",
        "entity_only_count",
        "main_entity_overlap",
        "entity_count_delta",
    ),
    "numbers": ("number_set_overlap", "number_conflict", "number_count_delta"),
    "time": ("absolute_hours_apart", "same_utc_day"),
    "source": (
        "same_outlet",
        "both_wire",
        "one_wire",
        "source_pair_prior",
    ),
}

ENTITY_LABELS = {"PERSON", "ORG", "GPE", "LOC"}
TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
NUMBER_RE = re.compile(
    r"(?<!\w)(?:[+-]?\d+(?:,\d{3})*(?:\.\d+)?|"
    r"one|two|three|four|five|six|seven|eight|nine|ten)(?!\w)",
    re.I,
)
WIRE_SOURCES = {"ap", "reuters", "afp", "wire", "ap_news"}
_NLP: Any = None
_ENTITY_CACHE: dict[str, dict[str, set[str]]] = {}


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    left = np.asarray(a, dtype=np.float64)
    right = np.asarray(b, dtype=np.float64)
    if left.ndim != 1 or right.ndim != 1 or left.shape != right.shape:
        raise ValueError("cosine inputs must be same-sized one-dimensional vectors")
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator == 0:
        return 0.0
    return float(np.clip(left @ right / denominator, -1.0, 1.0))


def char_ngram_jaccard(a: str, b: str, n: int = 3) -> float:
    if n < 1:
        raise ValueError("n must be positive")
    def grams(text: str) -> set[str]:
        normalized = " " + re.sub(r"\s+", " ", text.lower()).strip() + " "
        return {normalized[index:index + n] for index in range(max(0, len(normalized) - n + 1))}
    if not a.strip() and not b.strip():
        return 0.0
    left, right = grams(a), grams(b)
    return len(left & right) / len(left | right) if left or right else 0.0


def tokenize(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_RE.findall(text)]


def shared_token_count(a: str, b: str) -> int:
    return len(set(tokenize(a)) & set(tokenize(b)))


def shared_token_ratio(a: str, b: str) -> float:
    left, right = set(tokenize(a)), set(tokenize(b))
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def length_ratio(a: str, b: str) -> float:
    left, right = len(a), len(b)
    return min(left, right) / max(left, right) if max(left, right) else 0.0


def _load_nlp() -> Any:
    global _NLP
    if _NLP is None:
        import spacy

        try:
            _NLP = spacy.load(
                "en_core_web_sm",
                disable=["tagger", "parser", "attribute_ruler", "lemmatizer"],
            )
        except OSError as error:
            raise RuntimeError(
                "spaCy model en_core_web_sm is required for pair features. "
                "Install the project's pinned requirements and retry."
            ) from error
    return _NLP


def _entities_from_doc(doc: Any) -> dict[str, set[str]]:
    return {
        label: {
            ent.text.casefold()
            for ent in doc.ents
            if ent.label_ == label
        }
        for label in ENTITY_LABELS
    }


def extract_entities(text: str) -> dict[str, set[str]]:
    if text not in _ENTITY_CACHE:
        _ENTITY_CACHE[text] = _entities_from_doc(_load_nlp()(text))
        if len(_ENTITY_CACHE) > 20_000:
            _ENTITY_CACHE.pop(next(iter(_ENTITY_CACHE)))
    return _ENTITY_CACHE[text]


def prime_entity_cache(texts: Iterable[str]) -> None:
    missing = list(dict.fromkeys(text for text in texts if text not in _ENTITY_CACHE))
    if not missing:
        return
    nlp = _load_nlp()
    for text, doc in zip(missing, nlp.pipe(missing, batch_size=128), strict=True):
        _ENTITY_CACHE[text] = _entities_from_doc(doc)
    while len(_ENTITY_CACHE) > 20_000:
        _ENTITY_CACHE.pop(next(iter(_ENTITY_CACHE)))


def entity_overlap(a: str, b: str, label: str | None = None) -> float:
    left_entities = extract_entities(a)
    right_entities = extract_entities(b)
    if label:
        left, right = left_entities.get(label, set()), right_entities.get(label, set())
    else:
        left = set().union(*(values for values in left_entities.values()))
        right = set().union(*(values for values in right_entities.values()))
    return len(left & right) / len(left | right) if left or right else 0.0


def entity_only_count(a: str, b: str) -> int:
    left = set().union(*(values for values in extract_entities(a).values()))
    right = set().union(*(values for values in extract_entities(b).values()))
    return len(left ^ right)


def main_entity_appears_in_other(a: str, b: str) -> float:
    entities_a = set().union(*(values for values in extract_entities(a).values()))
    entities_b = set().union(*(values for values in extract_entities(b).values()))
    main_a = min(entities_a, key=lambda value: (-len(value), value)) if entities_a else ""
    main_b = min(entities_b, key=lambda value: (-len(value), value)) if entities_b else ""
    return float(
        (bool(main_a) and main_a in b.casefold())
        or (bool(main_b) and main_b in a.casefold())
    )


def number_set(text: str) -> set[str]:
    words = {"one": "1", "two": "2", "three": "3", "four": "4",
             "five": "5", "six": "6", "seven": "7", "eight": "8",
             "nine": "9", "ten": "10"}
    values = set()
    for match in NUMBER_RE.findall(text):
        key = match.lower()
        values.add(words.get(key, key.replace(",", "")))
    return values


def number_set_overlap(a: str, b: str) -> float:
    left, right = number_set(a), number_set(b)
    return len(left & right) / len(left | right) if left | right else 0.0


def number_conflict(a: str, b: str) -> float:
    pattern = re.compile(
        r"\b(\d+(?:,\d{3})*)\s+([A-Za-z][A-Za-z -]{0,25}?)(?=[,.;!?]|\b)",
        re.I,
    )
    def conflicts(text: str) -> set[tuple[str, str]]:
        return {
            (
                match.group(1).replace(",", ""),
                re.sub(r"\s+", " ", match.group(2)).strip().lower(),
            )
            for match in pattern.finditer(text)
        }
    left, right = conflicts(a), conflicts(b)
    return float(bool({
        noun for value, noun in left
        if any(other_noun == noun and other_value != value
               for other_value, other_noun in right)
    }))


def absolute_hours_apart(a_time: Any, b_time: Any) -> float:
    from hst.window import parse_headline_time
    left = (
        a_time
        if hasattr(a_time, "timestamp")
        else parse_headline_time({"published_at": str(a_time)})
    )
    right = (
        b_time
        if hasattr(b_time, "timestamp")
        else parse_headline_time({"published_at": str(b_time)})
    )
    if left is None or right is None:
        return 0.0
    return abs((left - right).total_seconds()) / 3600.0


def same_utc_day(a_time: Any, b_time: Any) -> float:
    from hst.window import parse_headline_time
    left = (
        a_time
        if hasattr(a_time, "timestamp")
        else parse_headline_time({"published_at": str(a_time)})
    )
    right = (
        b_time
        if hasattr(b_time, "timestamp")
        else parse_headline_time({"published_at": str(b_time)})
    )
    if left is None or right is None:
        return 0.0
    return float(left.date() == right.date())


def source_pair_prior(
    source_a: str,
    source_b: str,
    priors: Mapping[tuple[str, str], float],
    *,
    smoothing: float = 10.0,
) -> float:
    key = tuple(sorted((source_a, source_b)))
    return float(priors.get(key, 0.5))


class PairFeatureExtractor:
    """Fits all data-dependent features on training headlines only."""

    def __init__(
        self,
        train_headline_ids: Iterable[str],
        headlines: Mapping[str, Mapping[str, Any]],
        train_pairs: Sequence[Mapping[str, Any]],
    ) -> None:
        train_ids = set(train_headline_ids)
        missing = sorted(train_ids - set(headlines))
        if missing:
            raise ValueError(f"training split references missing headlines: {missing[:5]}")
        for pair in train_pairs:
            if pair["a_id"] not in train_ids or pair["b_id"] not in train_ids:
                raise ValueError("training pairs must only reference training-split headlines")
        texts = [str(headlines[headline_id]["title_clean"]) for headline_id in sorted(train_ids)]
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1)
        self.vectorizer.fit(texts)
        self.headlines = headlines
        self._tfidf_vectors = {
            text: row
            for text, row in zip(
                dict.fromkeys(str(row["title_clean"]) for row in headlines.values()),
                self.vectorizer.transform(
                    list(dict.fromkeys(str(row["title_clean"]) for row in headlines.values()))
                ),
                strict=True,
            )
        }
        positive_source_pairs: dict[tuple[str, str], list[int]] = {}
        for pair in train_pairs:
            a = str(pair["a_id"])
            b = str(pair["b_id"])
            if a not in headlines or b not in headlines:
                continue
            source_a = str(headlines[a].get("source_id", ""))
            source_b = str(headlines[b].get("source_id", ""))
            key = tuple(sorted((source_a, source_b)))
            bucket = positive_source_pairs.setdefault(key, [0, 0])
            bucket[1] += 1
            bucket[0] += int(pair.get("label", 0)) == 1
        self.source_priors = {
            key: (positive + 1.0) / (total + 2.0)
            for key, (positive, total) in positive_source_pairs.items()
        }

    def tfidf_cosine(self, a: str, b: str) -> float:
        left = self._tfidf_vectors.get(a)
        right = self._tfidf_vectors.get(b)
        if left is None:
            left = self.vectorizer.transform([a])[0]
            self._tfidf_vectors[a] = left
        if right is None:
            right = self.vectorizer.transform([b])[0]
            self._tfidf_vectors[b] = right
        return float(np.clip(left.multiply(right).sum(), 0.0, 1.0))

    def vector(
        self,
        pair: Mapping[str, Any],
        *,
        minilm_embeddings: Mapping[str, Sequence[float]] | None = None,
        secondary_embeddings: Mapping[str, Sequence[float]] | None = None,
    ) -> dict[str, float]:
        a_id, b_id = str(pair["a_id"]), str(pair["b_id"])
        a, b = self.headlines[a_id], self.headlines[b_id]
        title_a, title_b = str(a["title_clean"]), str(b["title_clean"])
        entities_a = extract_entities(title_a)
        entities_b = extract_entities(title_b)
        all_a = set().union(*(values for values in entities_a.values()))
        all_b = set().union(*(values for values in entities_b.values()))
        main_a = min(all_a, key=lambda value: (-len(value), value)) if all_a else ""
        main_b = min(all_b, key=lambda value: (-len(value), value)) if all_b else ""

        minilm = 0.0
        secondary = 0.0
        if minilm_embeddings:
            minilm = cosine_similarity(minilm_embeddings[a_id], minilm_embeddings[b_id])
        if secondary_embeddings:
            secondary = cosine_similarity(secondary_embeddings[a_id], secondary_embeddings[b_id])

        source_a, source_b = str(a.get("source_id", "")), str(b.get("source_id", ""))
        is_wire_a = source_a.casefold() in WIRE_SOURCES
        is_wire_b = source_b.casefold() in WIRE_SOURCES

        entity_overlaps = {
            label: (
                len(entities_a[label] & entities_b[label])
                / len(entities_a[label] | entities_b[label])
                if entities_a[label] or entities_b[label]
                else 0.0
            )
            for label in ("PERSON", "ORG", "GPE", "LOC")
        }
        vector = {
            "minilm_cosine": minilm,
            "secondary_embedding_cosine": secondary,
            "tfidf_cosine": self.tfidf_cosine(title_a, title_b),
            "char_trigram_jaccard": char_ngram_jaccard(title_a, title_b),
            "shared_token_count": float(shared_token_count(title_a, title_b)),
            "shared_token_ratio": shared_token_ratio(title_a, title_b),
            "length_ratio": length_ratio(title_a, title_b),
            "person_overlap": entity_overlaps["PERSON"],
            "org_overlap": entity_overlaps["ORG"],
            "gpe_overlap": entity_overlaps["GPE"],
            "loc_overlap": entity_overlaps["LOC"],
            "entity_jaccard": (
                len(all_a & all_b) / len(all_a | all_b)
                if all_a or all_b else 0.0
            ),
            "entity_only_count": float(len(all_a ^ all_b)),
            "main_entity_overlap": float(
                (bool(main_a) and main_a in title_b.casefold())
                or (bool(main_b) and main_b in title_a.casefold())
            ),
            "number_set_overlap": number_set_overlap(title_a, title_b),
            "number_conflict": number_conflict(title_a, title_b),
            "absolute_hours_apart": absolute_hours_apart(
                a.get("published_at") or a.get("first_seen_at"),
                b.get("published_at") or b.get("first_seen_at"),
            ),
            "same_utc_day": same_utc_day(
                a.get("published_at") or a.get("first_seen_at"),
                b.get("published_at") or b.get("first_seen_at"),
            ),
            "same_outlet": float(source_a == source_b),
            "both_wire": float(is_wire_a and is_wire_b),
            "one_wire": float(is_wire_a != is_wire_b),
            "source_pair_prior": source_pair_prior(source_a, source_b, self.source_priors),
            "title_length_delta": abs(len(title_a) - len(title_b)),
            "number_count_delta": abs(len(number_set(title_a)) - len(number_set(title_b))),
            "entity_count_delta": abs(len(all_a) - len(all_b)),
        }
        return {name: float(vector[name]) for name in FEATURE_NAMES}

    def matrix(
        self,
        pairs: Sequence[Mapping[str, Any]],
        *,
        minilm_embeddings: Mapping[str, Sequence[float]] | None = None,
        secondary_embeddings: Mapping[str, Sequence[float]] | None = None,
        feature_names: Sequence[str] = FEATURE_NAMES,
    ) -> np.ndarray:
        unknown = set(feature_names) - set(FEATURE_NAMES)
        if unknown:
            raise ValueError(f"unknown feature names: {sorted(unknown)}")
        prime_entity_cache(
            self.headlines[headline_id]["title_clean"]
            for pair in pairs
            for headline_id in (str(pair["a_id"]), str(pair["b_id"]))
        )
        rows = [
            [
                values[name]
                for name in feature_names
            ]
            for values in (
                self.vector(
                    pair,
                    minilm_embeddings=minilm_embeddings,
                    secondary_embeddings=secondary_embeddings,
                )
                for pair in pairs
            )
        ]
        return np.asarray(rows, dtype=np.float64).reshape(len(pairs), len(feature_names))
