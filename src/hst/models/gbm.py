"""Logistic and LightGBM pair classifiers."""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
except (ImportError, ModuleNotFoundError):
    lgb = None


class LogisticPairModel:
    def __init__(self, class_weight: str | dict[int, float] | None = None) -> None:
        self.scaler = StandardScaler()
        self.model = LogisticRegression(
            max_iter=1000,
            class_weight=class_weight,
            random_state=1337,
        )

    def fit(self, features: np.ndarray, labels: Sequence[int]) -> LogisticPairModel:
        matrix = np.asarray(features, dtype=np.float64)
        if matrix.ndim != 2:
            raise ValueError("features must be a two-dimensional matrix")
        scaled = self.scaler.fit_transform(matrix)
        self.model.fit(scaled, np.asarray(labels, dtype=np.int64))
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        matrix = np.asarray(features, dtype=np.float64)
        if matrix.ndim != 2:
            raise ValueError("features must be a two-dimensional matrix")
        probabilities = self.model.predict_proba(self.scaler.transform(matrix))
        return probabilities[:, 1]


class LightGBMPairModel:
    def __init__(self, parameters: dict[str, Any] | None = None) -> None:
        self.parameters = {
            "objective": "binary",
            "metric": "binary_logloss",
            "verbosity": -1,
            "seed": 1337,
            "n_estimators": 300,
        }
        if parameters:
            self.parameters.update(parameters)
        self.model: Any = None

    def fit(
        self,
        features: np.ndarray,
        labels: Sequence[int],
    ) -> LightGBMPairModel:
        matrix = np.asarray(features, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int64)
        if lgb is not None:
            self.model = lgb.LGBMClassifier(**self.parameters)
            self.model.fit(matrix, y)
        else:
            from sklearn.ensemble import HistGradientBoostingClassifier
            self.model = HistGradientBoostingClassifier(random_state=1337)
            self.model.fit(matrix, y)
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("model has not been fitted")
        matrix = np.asarray(features, dtype=np.float64)
        if hasattr(self.model, "booster_"):
            return np.asarray(self.model.booster_.predict(matrix), dtype=np.float64)
        probabilities = self.model.predict_proba(matrix)
        return np.asarray(probabilities[:, 1], dtype=np.float64)

    def save(self, path: str | Path) -> None:
        if lgb is None or not hasattr(self.model, "booster_"):
            raise RuntimeError("native LightGBM model is unavailable")
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.model.booster_.save_model(str(destination))


def train_logistic(
    features: np.ndarray,
    labels: Sequence[int],
    class_weight: str | None = None,
) -> LogisticPairModel:
    return LogisticPairModel(class_weight=class_weight).fit(features, labels)


def train_lightgbm(
    features: np.ndarray,
    labels: Sequence[int],
    parameters: dict[str, Any] | None = None,
) -> LightGBMPairModel:
    return LightGBMPairModel(parameters).fit(features, labels)


def train_fixed_lightgbm(
    features: np.ndarray,
    labels: Sequence[int],
    *,
    seed: int = 1337,
) -> LightGBMPairModel:
    """Fit the fixed, untuned learner used by label-efficiency experiments."""
    return LightGBMPairModel({
        "n_estimators": 200,
        "learning_rate": 0.04,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 10,
        "class_weight": "balanced",
        "n_jobs": 1,
        "seed": seed,
    }).fit(features, labels)


def grouped_pair_folds(
    pairs: Sequence[dict[str, Any]],
    story_by_headline: dict[str, str],
    *,
    n_splits: int = 5,
    seed: int = 1337,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Make folds with disjoint story groups; omit cross-fold negative pairs."""
    if n_splits < 2:
        raise ValueError("n_splits must be at least two")
    endpoint_stories = []
    for pair in pairs:
        try:
            endpoint_stories.append((
                story_by_headline[pair["a_id"]],
                story_by_headline[pair["b_id"]],
            ))
        except KeyError as error:
            raise ValueError(f"pair has no story assignment: {error.args[0]}") from error
    story_ids = sorted({story for endpoints in endpoint_stories for story in endpoints})
    if len(story_ids) < n_splits:
        raise ValueError("not enough stories for requested grouped folds")
    random.Random(seed).shuffle(story_ids)
    story_folds = [set(story_ids[index::n_splits]) for index in range(n_splits)]
    folds = []
    for held_out in story_folds:
        train_indices = []
        validation_indices = []
        for index, (first_story, second_story) in enumerate(endpoint_stories):
            first_held = first_story in held_out
            second_held = second_story in held_out
            if first_held and second_held:
                validation_indices.append(index)
            elif not first_held and not second_held:
                train_indices.append(index)
        if train_indices and validation_indices:
            folds.append((
                np.asarray(train_indices, dtype=np.int64),
                np.asarray(validation_indices, dtype=np.int64),
            ))
    if len(folds) < 2:
        raise ValueError("grouped pair folds produced fewer than two usable folds")
    return folds


def search_lightgbm(
    features: np.ndarray,
    labels: Sequence[int],
    pairs: Sequence[dict[str, Any]],
    story_by_headline: dict[str, str],
    *,
    n_trials: int = 12,
    n_splits: int = 5,
    seed: int = 1337,
) -> tuple[LightGBMPairModel, dict[str, Any]]:
    """Random-search LightGBM on story-disjoint folds, then refit on all training data."""
    if not 1 <= n_trials <= 30:
        raise ValueError("n_trials must be between 1 and 30")
    if lgb is None:
        raise RuntimeError("LightGBM is required for Phase 4 model comparison")

    from sklearn.metrics import average_precision_score

    matrix = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if matrix.ndim != 2 or len(matrix) != len(y) or len(pairs) != len(y):
        raise ValueError("features, labels, and pairs must have matching rows")
    folds = grouped_pair_folds(
        pairs,
        story_by_headline,
        n_splits=n_splits,
        seed=seed,
    )
    rng = random.Random(seed)
    candidates = []
    for trial_index in range(n_trials):
        candidates.append({
            "objective": "binary",
            "metric": "binary_logloss",
            "verbosity": -1,
            "seed": seed + trial_index,
            "n_estimators": 600,
            "learning_rate": rng.choice([0.02, 0.04, 0.07]),
            "num_leaves": rng.choice([7, 15, 31]),
            "max_depth": rng.choice([-1, 4, 6]),
            "min_child_samples": rng.choice([10, 20, 35]),
            "reg_lambda": rng.choice([0.0, 1.0, 5.0]),
            "colsample_bytree": rng.choice([0.8, 1.0]),
            "class_weight": "balanced" if trial_index % 2 else None,
        })

    results = []
    for trial_index, parameters in enumerate(candidates):
        fold_scores = []
        best_iterations = []
        for train_indices, validation_indices in folds:
            if (
                len(np.unique(y[train_indices])) < 2
                or len(np.unique(y[validation_indices])) < 2
            ):
                continue
            estimator = lgb.LGBMClassifier(**parameters, n_jobs=1)
            estimator.fit(
                matrix[train_indices],
                y[train_indices],
                eval_set=[(matrix[validation_indices], y[validation_indices])],
                callbacks=[lgb.early_stopping(40, verbose=False)],
            )
            validation_scores = estimator.predict_proba(matrix[validation_indices])[:, 1]
            fold_scores.append(
                float(average_precision_score(y[validation_indices], validation_scores))
            )
            best_iterations.append(int(estimator.best_iteration_ or parameters["n_estimators"]))
        if fold_scores:
            results.append({
                "trial": trial_index,
                "class_weight": parameters["class_weight"],
                "mean_grouped_cv_average_precision": float(np.mean(fold_scores)),
                "mean_best_iteration": int(np.median(best_iterations)),
                "parameters": parameters,
            })
    if not results:
        raise ValueError("LightGBM search did not produce any valid grouped-fold scores")
    best = max(
        results,
        key=lambda result: (
            result["mean_grouped_cv_average_precision"],
            result["class_weight"] is None,
        ),
    )
    final_parameters = dict(best["parameters"])
    final_parameters["n_estimators"] = max(20, best["mean_best_iteration"])
    model = LightGBMPairModel(final_parameters).fit(matrix, y)
    weight_comparison = {}
    for weight in (None, "balanced"):
        weight_results = [
            result["mean_grouped_cv_average_precision"]
            for result in results
            if result["class_weight"] == weight
        ]
        weight_comparison["none" if weight is None else weight] = (
            float(max(weight_results)) if weight_results else None
        )
    return model, {
        "trials": len(candidates),
        "folds": len(folds),
        "best_parameters": final_parameters,
        "best_grouped_cv_average_precision": best["mean_grouped_cv_average_precision"],
        "class_weight_comparison": weight_comparison,
        "trial_results": results,
    }


def mean_absolute_feature_importance(
    model: LogisticPairModel | LightGBMPairModel,
    features: np.ndarray,
    feature_names: Sequence[str],
) -> list[dict[str, float | str]]:
    """Return mean absolute SHAP values when SHAP is available, with a linear fallback."""
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(feature_names):
        raise ValueError("feature matrix and feature names must have matching widths")
    values: np.ndarray
    try:
        import shap
        if isinstance(model, LightGBMPairModel) and model.model is not None:
            explainer = shap.TreeExplainer(model.model)
            shap_values = explainer.shap_values(matrix)
            if isinstance(shap_values, list):
                shap_values = shap_values[-1]
            values = np.asarray(shap_values)
        else:
            explainer = shap.LinearExplainer(model.model, model.scaler.transform(matrix))
            values = np.asarray(explainer.shap_values(model.scaler.transform(matrix)))
    except (ImportError, ValueError, RuntimeError, AttributeError):
        if isinstance(model, LightGBMPairModel) and model.model is not None:
            importances = getattr(model.model, "feature_importances_", None)
            if importances is None:
                importances = np.ones(matrix.shape[1], dtype=np.float64)
        else:
            importances = np.abs(model.model.coef_[0])
        values = np.broadcast_to(
            np.asarray(importances, dtype=np.float64).reshape(1, -1),
            (matrix.shape[0], matrix.shape[1]),
        )
    mean_absolute = np.mean(np.abs(values), axis=0)
    return [
        {"feature": name, "mean_absolute_shap": float(score)}
        for name, score in sorted(
            zip(feature_names, mean_absolute, strict=True),
            key=lambda item: item[1],
            reverse=True,
        )[:15]
    ]
