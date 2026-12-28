import pytest
import spacy

import hst.features as features
from hst.features import (
    FEATURE_NAMES,
    PairFeatureExtractor,
    extract_entities,
    number_set_overlap,
)


def test_entity_extractor_requires_the_pinned_language_model(monkeypatch):
    features._NLP = None
    features._ENTITY_CACHE.pop("Ukraine reports an attack", None)

    def missing_model(_name, **_kwargs):
        raise OSError("model is not installed")

    monkeypatch.setattr(spacy, "load", missing_model)
    with pytest.raises(RuntimeError, match="en_core_web_sm is required"):
        extract_entities("Ukraine reports an attack")


def test_entity_features_treat_no_entities_as_no_evidence(monkeypatch):
    empty_entities = {label: set() for label in features.ENTITY_LABELS}
    monkeypatch.setattr(features, "extract_entities", lambda _text: empty_entities)

    headlines = {
        name: {
            "title_clean": f"headline {name}",
            "source_id": name,
            "published_at": "2026-11-20T12:00:00Z",
        }
        for name in ("one", "two")
    }
    pair = {"a_id": "one", "b_id": "two", "label": 0}
    vectors = {"one": [1.0, 0.0], "two": [0.0, 1.0]}
    values = PairFeatureExtractor(set(headlines), headlines, [pair]).vector(
        pair, minilm_embeddings=vectors, secondary_embeddings=vectors
    )

    assert [values[name] for name in features.FEATURE_GROUPS["entities"]] == [0.0] * len(
        features.FEATURE_GROUPS["entities"]
    )


def test_number_overlap_treats_no_numbers_as_no_evidence():
    assert number_set_overlap("No casualties reported", "Officials investigate") == 0.0


def test_installed_spacy_model_extracts_entities():
    entities = extract_entities("Ukraine and Poland discuss the incident.")
    all_entities = set().union(*entities.values())

    assert "ukraine" in all_entities
    assert "poland" in all_entities


def test_pair_features_are_symmetric():
    headlines = {
        "a": {
            "title_clean": "Zelensky visits Kyiv after drone attack",
            "source_id": "source-a",
            "published_at": "2026-11-20T12:00:00Z",
        },
        "b": {
            "title_clean": "Drone attack: Zelensky visits Kyiv",
            "source_id": "source-b",
            "published_at": "2026-11-20T15:00:00Z",
        },
    }
    training_pair = {"a_id": "a", "b_id": "b", "label": 1}
    extractor = PairFeatureExtractor(
        {"a", "b"},
        headlines,
        [training_pair],
    )
    embedding_map = {"a": [1.0, 0.0], "b": [0.8, 0.6]}

    forward = extractor.vector(
        training_pair,
        minilm_embeddings=embedding_map,
        secondary_embeddings=embedding_map,
    )
    reverse = extractor.vector(
        {"a_id": "b", "b_id": "a", "label": 1},
        minilm_embeddings=embedding_map,
        secondary_embeddings=embedding_map,
    )

    assert list(forward) == FEATURE_NAMES
    assert forward == pytest.approx(reverse)
    assert forward["minilm_cosine"] == pytest.approx(0.8)
    assert forward["secondary_embedding_cosine"] == pytest.approx(0.8)


def test_feature_fitting_uses_only_training_headlines_and_pairs():
    headlines = {
        "train-a": {
            "title_clean": "Training headline moonbase",
            "source_id": "source-a",
            "published_at": "2026-11-20T12:00:00Z",
        },
        "train-b": {
            "title_clean": "Training headline moonbase launch",
            "source_id": "source-b",
            "published_at": "2026-11-20T13:00:00Z",
        },
        "heldout": {
            "title_clean": "zzunseenquasar incident",
            "source_id": "source-c",
            "published_at": "2026-11-21T12:00:00Z",
        },
    }
    training_pair = {"a_id": "train-a", "b_id": "train-b", "label": 1}
    extractor = PairFeatureExtractor(
        {"train-a", "train-b"},
        headlines,
        [training_pair],
    )

    assert "zzun" not in set(extractor.vectorizer.get_feature_names_out())
    assert set(extractor.source_priors) == {("source-a", "source-b")}
    with pytest.raises(ValueError, match="training-split headlines"):
        PairFeatureExtractor(
            {"train-a", "train-b"},
            headlines,
            [training_pair, {"a_id": "train-a", "b_id": "heldout", "label": 0}],
        )
