"""Spec Phase 8 weak-label ablation: does adding weak positives to training help or hurt?"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from hst.eval.metrics import bootstrap_average_precision_difference_by_story, pair_metrics
from hst.eval.pair import _story_groups
from hst.features import PairFeatureExtractor
from hst.models.gbm import train_fixed_lightgbm


def filter_weak_pairs(
    weak_pairs: Sequence[dict[str, Any]],
    *,
    gold_pair_ids: set[str],
    excluded_headline_ids: set[str],
    headline_ids: set[str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Keep weak pairs usable for training only.

    Drops pairs that already have a gold label (gold wins), pairs touching validation or test
    headlines (weak labels never reach evaluation), and pairs with endpoints outside the
    snapshot (their features cannot be computed).
    """
    kept: list[dict[str, Any]] = []
    dropped = {"already_gold_labeled": 0, "touches_held_out_headline": 0, "outside_snapshot": 0}
    seen: set[str] = set()
    for pair in weak_pairs:
        endpoints = {pair["a_id"], pair["b_id"]}
        if pair["pair_id"] in seen:
            continue
        if pair["pair_id"] in gold_pair_ids:
            dropped["already_gold_labeled"] += 1
        elif endpoints & excluded_headline_ids:
            dropped["touches_held_out_headline"] += 1
        elif not endpoints <= headline_ids:
            dropped["outside_snapshot"] += 1
        else:
            kept.append(pair)
            seen.add(pair["pair_id"])
    return kept, dropped


def weak_label_ablation(
    gold_train: Sequence[dict[str, Any]],
    test_pairs: Sequence[dict[str, Any]],
    weak_variants: Mapping[str, Sequence[dict[str, Any]]],
    headlines: dict[str, dict[str, Any]],
    story_by_headline: Mapping[str, str],
    minilm_embeddings: Mapping[str, Sequence[float]],
    secondary_embeddings: Mapping[str, Sequence[float]],
    *,
    excluded_headline_ids: set[str],
    gold_pair_ids: set[str],
    n_bootstrap: int = 2000,
    seed: int = 1337,
) -> dict[str, Any]:
    """Train the fixed LightGBM on gold training pairs with and without each weak-pair set.

    Every variant refits the feature extractor on its own training pairs and is scored on the
    fixed group-test split, reporting PR-AUC and the paired story-bootstrap difference from the
    gold-only model.
    """

    def fit_and_score(train_pairs: Sequence[dict[str, Any]]) -> list[float]:
        training_ids = {hid for pair in train_pairs for hid in (pair["a_id"], pair["b_id"])}
        extractor = PairFeatureExtractor(training_ids, headlines, list(train_pairs))

        def matrix(pairs: Sequence[dict[str, Any]]):
            return extractor.matrix(
                pairs,
                minilm_embeddings=minilm_embeddings,
                secondary_embeddings=secondary_embeddings,
            )

        model = train_fixed_lightgbm(
            matrix(train_pairs),
            [int(pair["label"]) for pair in train_pairs],
            seed=seed,
        )
        return model.predict_proba(matrix(test_pairs)).tolist()

    test_labels = [int(pair["label"]) for pair in test_pairs]
    groups = _story_groups(test_pairs, story_by_headline)
    gold_scores = fit_and_score(gold_train)
    report: dict[str, Any] = {
        "classifier": "fixed_lightgbm_200_estimators",
        "evaluation": "group_test",
        "n_test_pairs": len(test_pairs),
        "n_gold_training_pairs": len(gold_train),
        "without_weak": {
            "average_precision": pair_metrics(test_labels, gold_scores)["average_precision"],
        },
        "variants": {},
    }
    for name, weak_pairs in weak_variants.items():
        kept, dropped = filter_weak_pairs(
            weak_pairs,
            gold_pair_ids=gold_pair_ids,
            excluded_headline_ids=excluded_headline_ids,
            headline_ids=set(headlines),
        )
        variant: dict[str, Any] = {
            "n_weak_pairs_offered": len(weak_pairs),
            "n_weak_pairs_used": len(kept),
            "dropped": dropped,
        }
        if not kept:
            variant["status"] = "skipped"
            variant["reason"] = "no weak pairs remain after training-only filtering"
        else:
            scores = fit_and_score([*gold_train, *kept])
            difference = bootstrap_average_precision_difference_by_story(
                test_labels,
                gold_scores,
                scores,
                groups,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
            variant.update({
                "status": "computed",
                "average_precision": pair_metrics(test_labels, scores)["average_precision"],
                "difference_vs_without_weak": {
                    "average_precision_difference": difference["average_precision_difference"],
                    "ci_95": difference["ci_95"],
                    "n_bootstrap_valid": difference["n_bootstrap_valid"],
                },
            })
        report["variants"][name] = variant
    return report
