import sys
from types import ModuleType

import numpy as np
import pytest

from hst.models.cross_encoder import (
    CrossEncoderInference,
    build_stacked_features,
    grouped_oof_scores,
    validate_oof_scores,
)
from hst.models.cross_encoder_train import _score_model


def test_grouped_oof_scores_never_score_from_model_that_saw_endpoint_story():
    pairs = []
    story_by_headline = {}
    for index in range(10):
        story = f"story-{index}"
        story_by_headline[f"a-{index}"] = story
        story_by_headline[f"b-{index}"] = story
        pairs.append({"a_id": f"a-{index}", "b_id": f"b-{index}", "label": 1})
    for first in range(10):
        for second in range(first + 1, 10):
            pairs.append({
                "a_id": f"a-{first}",
                "b_id": f"a-{second}",
                "label": 0,
            })

    model_exclusions = []

    def fit_predict(train, validation, all_pairs):
        train_stories = {
            story_by_headline[all_pairs[index][endpoint]]
            for index in train
            for endpoint in ("a_id", "b_id")
        }
        validation_stories_in_model = set()
        for index in validation:
            validation_stories = {
                story_by_headline[all_pairs[index]["a_id"]],
                story_by_headline[all_pairs[index]["b_id"]],
            }
            assert validation_stories.isdisjoint(train_stories)
            validation_stories_in_model.update(validation_stories)
        model_exclusions.append(frozenset(validation_stories_in_model))
        return [0.8] * len(validation)

    scores = grouped_oof_scores(
        pairs,
        story_by_headline,
        fit_predict,
        n_splits=5,
    )

    assert len(scores) == len(pairs)
    assert np.isfinite(scores).all()
    assert len(model_exclusions) == 15
    validate_oof_scores(pairs, story_by_headline, scores)


def test_build_stacked_features_appends_cross_encoder_score():
    matrix = build_stacked_features(
        np.asarray([[1.0, 2.0], [3.0, 4.0]]),
        [0.2, 0.9],
    )
    assert matrix.shape == (2, 3)
    assert matrix[:, -1].tolist() == [0.2, 0.9]


def test_grouped_oof_scores_reject_missing_story_assignment():
    with pytest.raises(ValueError, match="no story assignment"):
        grouped_oof_scores(
            [{"a_id": "a", "b_id": "b"}],
            {},
            lambda train, validation, pairs: [0.5],
            n_splits=2,
        )


def test_inference_converts_single_logit_outputs_to_probabilities(monkeypatch):
    torch = pytest.importorskip("torch")

    class Tokenizer:
        def __call__(self, _pairs, **_kwargs):
            return {"input_ids": torch.tensor([[2.0], [-2.0]])}

    class Classifier:
        def __call__(self, input_ids):
            return type("Output", (), {"logits": input_ids})()

    class Model:
        tokenizer = Tokenizer()
        model = Classifier()
        device = "cpu"
        max_length = 8

        def eval(self):
            return self

    inferencer = CrossEncoderInference(batch_size=2)
    monkeypatch.setattr(inferencer, "_load_model", lambda: Model())
    scores = inferencer.predict_pairs([("a", "b"), ("c", "d")])

    assert scores[0] == pytest.approx(1.0 / (1.0 + np.exp(-2.0)))
    assert scores[1] == pytest.approx(1.0 / (1.0 + np.exp(2.0)))


def test_training_pair_scores_sigmoid_raw_logits():
    class Model:
        def predict(self, _pairs, **_kwargs):
            return np.asarray([-2.0, 2.0])

    pairs = [
        {"a_id": "a1", "b_id": "b1", "label": 0},
        {"a_id": "a2", "b_id": "b2", "label": 1},
    ]
    headlines = {
        "a1": {"title_clean": "first a"},
        "b1": {"title_clean": "first b"},
        "a2": {"title_clean": "second a"},
        "b2": {"title_clean": "second b"},
    }

    scores = _score_model(Model(), pairs, headlines, batch_size=2)

    assert scores.tolist() == pytest.approx([
        1.0 / (1.0 + np.exp(2.0)),
        1.0 / (1.0 + np.exp(-2.0)),
    ])


def test_int8_loader_replaces_sentence_transformers_model(monkeypatch):
    torch = pytest.importorskip("torch")

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(2, 1)

    class Transformer:
        def __init__(self):
            self.model = TinyModel()

        @property
        def auto_model(self):
            return self.model

    class FakeCrossEncoder:
        def __init__(self, *_args, **_kwargs):
            self.transformer = Transformer()

        @property
        def model(self):
            return self.transformer.auto_model

        def __getitem__(self, index):
            assert index == 0
            return self.transformer

        def eval(self):
            return self

    sentence_transformers = ModuleType("sentence_transformers")
    sentence_transformers.CrossEncoder = FakeCrossEncoder
    monkeypatch.setitem(sys.modules, "sentence_transformers", sentence_transformers)

    inferencer = CrossEncoderInference(quantized=True)
    loaded = inferencer._load_model()

    assert any(
        isinstance(module, torch.ao.nn.quantized.dynamic.Linear)
        for module in loaded.model.modules()
    )
