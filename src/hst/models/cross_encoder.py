"""Cross-encoder loading, CPU inference, and leakage-safe stacking helpers."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def build_pair_texts(
    pairs: Sequence[Mapping[str, Any]],
    headlines: Mapping[str, Mapping[str, Any]],
) -> list[list[str]]:
    """Return sentence-pair inputs in the repository's headline contract."""
    texts = []
    for pair in pairs:
        try:
            first = headlines[pair["a_id"]]["title_clean"]
            second = headlines[pair["b_id"]]["title_clean"]
        except KeyError as error:
            raise ValueError(f"pair has no headline title: {error.args[0]}") from error
        texts.append([str(first), str(second)])
    return texts


class CrossEncoderInference:
    """Lazy-loading CPU cross-encoder with deterministic, batched inference."""

    def __init__(
        self,
        model_name_or_path: str | Path = DEFAULT_CROSS_ENCODER_MODEL,
        *,
        cache_dir: str | Path | None = None,
        quantized: bool = False,
        batch_size: int = 32,
        max_length: int = 128,
        device: str = "cpu",
    ) -> None:
        if batch_size < 1 or max_length < 1:
            raise ValueError("batch_size and max_length must be positive")
        self.model_name_or_path = str(model_name_or_path)
        self.cache_dir = str(Path(cache_dir).expanduser()) if cache_dir else None
        self.quantized = bool(quantized)
        self.batch_size = batch_size
        self.max_length = max_length
        self.device = device
        self.model: Any = None

    def _load_model(self) -> Any:
        if self.model is not None:
            return self.model
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as error:
            raise RuntimeError(
                "sentence-transformers is required for cross-encoder inference"
            ) from error
        kwargs: dict[str, Any] = {
            "device": self.device,
            "max_length": self.max_length,
        }
        if self.cache_dir:
            kwargs["cache_folder"] = self.cache_dir
        self.model = CrossEncoder(self.model_name_or_path, **kwargs)
        if self.quantized:
            try:
                import torch
            except ImportError as error:
                raise RuntimeError(
                    "PyTorch is required for dynamic int8 quantization"
                ) from error
            quantized_model = quantize_dynamic_int8(self.model)
            model_descriptor = getattr(type(self.model), "model", None)
            if isinstance(model_descriptor, property) and model_descriptor.fset is None:
                transformer = self.model[0]
                if not hasattr(transformer, "auto_model"):
                    raise RuntimeError(
                        "cross-encoder does not expose a replaceable transformer model"
                    )
                transformer.model = quantized_model
            elif hasattr(self.model, "model"):
                self.model.model = quantized_model
            else:
                self.model = quantized_model
            if not any(
                isinstance(module, torch.ao.nn.quantized.dynamic.Linear)
                for module in self.model.model.modules()
            ):
                raise RuntimeError("dynamic int8 quantization replaced no Linear layers")
        if hasattr(self.model, "eval"):
            self.model.eval()
        return self.model

    def predict_pairs(
        self,
        pair_texts: Sequence[Sequence[str]],
    ) -> np.ndarray:
        if not pair_texts:
            return np.empty(0, dtype=np.float64)
        if any(len(text_pair) != 2 for text_pair in pair_texts):
            raise ValueError("each cross-encoder input must contain exactly two texts")
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("PyTorch is required for cross-encoder inference") from error
        model = self._load_model()
        if not hasattr(model, "tokenizer") or not hasattr(model, "model"):
            raise RuntimeError("cross-encoder must expose a tokenizer and classifier")
        device = getattr(model, "device", self.device)
        scores = []
        with torch.inference_mode():
            for offset in range(0, len(pair_texts), self.batch_size):
                batch = pair_texts[offset:offset + self.batch_size]
                tokens = model.tokenizer(
                    [(str(pair[0]), str(pair[1])) for pair in batch],
                    padding=True,
                    truncation="longest_first",
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                tokens = {key: value.to(device) for key, value in tokens.items()}
                output = model.model(**tokens)
                logits = output.logits
                if logits.ndim == 1 or logits.shape[-1] == 1:
                    probabilities = torch.sigmoid(logits.reshape(-1))
                elif logits.shape[-1] == 2:
                    probabilities = torch.softmax(logits, dim=-1)[:, 1]
                else:
                    raise ValueError(
                        f"cross-encoder returned unsupported logit shape {tuple(logits.shape)}"
                    )
                scores.extend(probabilities.detach().cpu().tolist())
        result = np.asarray(scores, dtype=np.float64)
        if len(result) != len(pair_texts) or not np.isfinite(result).all():
            raise ValueError("cross-encoder returned invalid prediction scores")
        return np.clip(result, 0.0, 1.0)

    def predict(
        self,
        pairs: Sequence[Mapping[str, Any]],
        headlines: Mapping[str, Mapping[str, Any]],
    ) -> np.ndarray:
        return self.predict_pairs(build_pair_texts(pairs, headlines))


def quantize_dynamic_int8(model: Any) -> Any:
    """Apply torch dynamic int8 quantization to Linear layers when available."""
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("PyTorch is required for dynamic int8 quantization") from error

    underlying = getattr(model, "model", model)
    if not hasattr(underlying, "parameters"):
        raise RuntimeError("cross-encoder model does not expose a torch module")
    return torch.ao.quantization.quantize_dynamic(
        underlying,
        {torch.nn.Linear},
        dtype=torch.qint8,
    )


def grouped_oof_scores(
    pairs: Sequence[Mapping[str, Any]],
    story_by_headline: Mapping[str, str],
    fit_predict: Callable[
        [Sequence[int], Sequence[int], Sequence[Mapping[str, Any]]],
        Sequence[float],
    ],
    *,
    n_splits: int = 5,
    seed: int = 1337,
) -> np.ndarray:
    """
    Produce grouped out-of-fold scores.

    Pairs whose endpoint stories occupy different folds are scored by models that
    exclude both folds. This needs up to n_splits * (n_splits + 1) / 2 models, but
    ensures every pair is scored without either endpoint story entering training.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be at least two")
    for pair in pairs:
        if "a_id" not in pair or "b_id" not in pair:
            raise ValueError("pair has no story assignment")
        if pair["a_id"] not in story_by_headline or pair["b_id"] not in story_by_headline:
            missing = pair["a_id"] if pair["a_id"] not in story_by_headline else pair["b_id"]
            raise ValueError(f"pair has no story assignment: {missing}")
    story_ids = sorted(set(story_by_headline.values()))
    if len(story_ids) < n_splits:
        raise ValueError("not enough stories for requested grouped folds")

    import random

    shuffled = list(story_ids)
    random.Random(seed).shuffle(shuffled)
    story_fold = {
        story_id: fold_index
        for fold_index in range(n_splits)
        for story_id in shuffled[fold_index::n_splits]
    }
    pair_folds = []
    for pair in pairs:
        pair_folds.append(tuple(sorted({
            story_fold[story_by_headline[pair["a_id"]]],
            story_fold[story_by_headline[pair["b_id"]]],
        })))

    scores = np.full(len(pairs), np.nan, dtype=np.float64)
    held_out_fold_sets = sorted(set(pair_folds))
    for held_out in held_out_fold_sets:
        held_out_set = set(held_out)
        train_indices = [
            index for index, endpoint_folds in enumerate(pair_folds)
            if held_out_set.isdisjoint(endpoint_folds)
        ]
        validation_indices = [
            index for index, endpoint_folds in enumerate(pair_folds)
            if endpoint_folds == held_out
        ]
        if not train_indices:
            raise ValueError(
                f"no training pairs remain when excluding folds {held_out}"
            )
        if not validation_indices:
            raise ValueError(f"no out-of-fold pairs found for folds {held_out}")

        training_stories = {
            story_by_headline[pairs[index][endpoint]]
            for index in train_indices
            for endpoint in ("a_id", "b_id")
        }
        held_out_stories = {
            story_by_headline[pairs[index][endpoint]]
            for index in validation_indices
            for endpoint in ("a_id", "b_id")
        }
        if not training_stories.isdisjoint(held_out_stories):
            raise RuntimeError("grouped OOF fold leaked a held-out endpoint story")

        fold_scores = fit_predict(train_indices, validation_indices, pairs)
        if len(fold_scores) != len(validation_indices):
            raise ValueError("fold trainer returned an unexpected score count")
        for index, score in zip(validation_indices, fold_scores, strict=True):
            value = float(score)
            if not np.isfinite(value):
                raise ValueError("out-of-fold scores must be finite")
            scores[index] = np.clip(value, 0.0, 1.0)

    if not np.isfinite(scores).all():
        missing_count = int(np.isnan(scores).sum())
        raise ValueError(f"grouped OOF did not score {missing_count} training pairs")
    return scores


def validate_oof_scores(
    pairs: Sequence[Mapping[str, Any]],
    story_by_headline: Mapping[str, str],
    scores: Sequence[float],
) -> None:
    """Assert OOF coverage and basic score validity for paired headlines."""
    if len(pairs) != len(scores):
        raise ValueError("pairs and OOF scores must have the same length")
    for pair, score in zip(pairs, scores, strict=True):
        try:
            first_story = story_by_headline[pair["a_id"]]
            second_story = story_by_headline[pair["b_id"]]
        except KeyError as error:
            raise ValueError(f"pair has no story assignment: {error.args[0]}") from error
        if not np.isfinite(score):
            raise ValueError("out-of-fold score is missing")
        if not 0.0 <= float(score) <= 1.0:
            raise ValueError("out-of-fold score must be between zero and one")
        if first_story == second_story:
            continue
    return None


def build_stacked_features(
    engineered_features: np.ndarray,
    cross_encoder_scores: Sequence[float],
) -> np.ndarray:
    """Append the OOF cross-encoder score to an engineered-feature matrix."""
    engineered = np.asarray(engineered_features, dtype=np.float64)
    scores = np.asarray(cross_encoder_scores, dtype=np.float64).reshape(-1)
    if engineered.ndim != 2:
        raise ValueError("engineered_features must be a two-dimensional matrix")
    if len(engineered) != len(scores):
        raise ValueError("feature matrix and cross-encoder scores must have matching rows")
    if not np.isfinite(scores).all():
        raise ValueError("cross-encoder scores must be finite")
    return np.column_stack((engineered, np.clip(scores, 0.0, 1.0)))


def measure_inference_latency(
    pair_texts: Sequence[Sequence[str]],
    *,
    batch_size: int = 32,
    repeats: int = 3,
    model_name_or_path: str | Path = DEFAULT_CROSS_ENCODER_MODEL,
    quantized: bool = False,
    max_length: int = 128,
) -> dict[str, Any]:
    """Measure cold wall-clock inference, returning median and per-repeat latency."""
    if repeats < 1:
        raise ValueError("repeats must be positive")
    inferencer = CrossEncoderInference(
        model_name_or_path,
        quantized=quantized,
        batch_size=batch_size,
        max_length=max_length,
    )
    durations = []
    for _ in range(repeats):
        started = time.perf_counter()
        inferencer.predict_pairs(pair_texts)
        durations.append(time.perf_counter() - started)
    per_pair_ms = float(np.median(durations) * 1000.0 / max(len(pair_texts), 1))
    return {
        "n_pairs": len(pair_texts),
        "batch_size": batch_size,
        "repeats": repeats,
        "median_seconds": float(np.median(durations)),
        "median_ms_per_pair": per_pair_ms,
        "quantized_int8": quantized,
        "max_length": max_length,
    }
