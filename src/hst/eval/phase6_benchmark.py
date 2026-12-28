"""CPU latency and dynamic-int8 quality benchmark for the Phase 6 cross-encoder."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from hst.eval.metrics import (
    bootstrap_average_precision_difference_by_story,
    pair_metrics,
)
from hst.models.baseline import tune_cosine_threshold
from hst.models.cross_encoder import CrossEncoderInference, measure_inference_latency
from hst.schemas import make_pair_id


def _story_groups(
    pairs: Sequence[Mapping[str, Any]],
    story_by_headline: Mapping[str, str],
) -> list[str | tuple[str, str]]:
    groups = []
    for pair in pairs:
        first = story_by_headline[pair["a_id"]]
        second = story_by_headline[pair["b_id"]]
        groups.append(first if first == second else tuple(sorted((first, second))))
    return groups


def benchmark_phase6_cross_encoder(
    pairs: Sequence[Mapping[str, Any]],
    candidates: Sequence[Mapping[str, Any]],
    headlines: Mapping[str, Mapping[str, Any]],
    story_by_headline: Mapping[str, str],
    split_payload: Mapping[str, Any],
    model_path: str | Path,
    output_dir: str | Path,
    *,
    latency_pairs: int = 5000,
    batch_size: int = 32,
    max_length: int = 128,
    latency_repeats: int = 3,
    n_bootstrap: int = 1000,
    seed: int = 1337,
) -> dict[str, Any]:
    """Benchmark FP32/int8 inference and write group candidate predictions."""
    if latency_pairs < 1 or batch_size < 1 or latency_repeats < 1:
        raise ValueError("latency pair count, batch size, and repeats must be positive")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    if latency_pairs > len(candidates):
        raise ValueError(
            f"requested {latency_pairs} latency pairs, but only {len(candidates)} candidates exist"
        )

    pair_by_id = {str(pair["pair_id"]): pair for pair in pairs}
    if len(pair_by_id) != len(pairs):
        raise ValueError("gold pair IDs must be unique")
    group = split_payload["group"]
    validation_pairs = [pair_by_id[pair_id] for pair_id in group["validation_pair_ids"]]
    test_pairs = [pair_by_id[pair_id] for pair_id in group["test_pair_ids"]]
    validation_story_ids = set(group["validation_story_ids"])
    test_story_ids = set(group["test_story_ids"])
    snapshot_ids = set(headlines)

    candidate_partitions = {
        "validation": [
            pair for pair in candidates
            if pair["a_id"] in snapshot_ids
            and pair["b_id"] in snapshot_ids
            and story_by_headline[pair["a_id"]] in validation_story_ids
            and story_by_headline[pair["b_id"]] in validation_story_ids
        ],
        "group_test": [
            pair for pair in candidates
            if pair["a_id"] in snapshot_ids
            and pair["b_id"] in snapshot_ids
            and story_by_headline[pair["a_id"]] in test_story_ids
            and story_by_headline[pair["b_id"]] in test_story_ids
        ],
    }

    pairs_to_score: dict[str, tuple[str, str]] = {}
    for pair in (*validation_pairs, *test_pairs):
        pair_id = str(pair["pair_id"])
        pairs_to_score[pair_id] = (pair["a_id"], pair["b_id"])
    for partition_pairs in candidate_partitions.values():
        for pair in partition_pairs:
            pair_id = make_pair_id(pair["a_id"], pair["b_id"])
            key = (pair["a_id"], pair["b_id"])
            previous = pairs_to_score.setdefault(pair_id, key)
            if previous != key:
                raise ValueError(
                    "duplicate cross-encoder pair ID with different endpoints: "
                    f"{pair_id}"
                )

    ordered_pair_ids = sorted(pairs_to_score)
    pair_texts = [
        [
            str(headlines[pairs_to_score[pair_id][0]]["title_clean"]),
            str(headlines[pairs_to_score[pair_id][1]]["title_clean"]),
        ]
        for pair_id in ordered_pair_ids
    ]
    score_by_mode: dict[str, dict[str, float]] = {}
    for mode, quantized in (("fp32", False), ("dynamic_int8", True)):
        inferencer = CrossEncoderInference(
            model_path,
            quantized=quantized,
            batch_size=batch_size,
            max_length=max_length,
            device="cpu",
        )
        values = inferencer.predict_pairs(pair_texts)
        if not np.isfinite(values).all():
            raise ValueError(f"{mode} inference produced non-finite scores")
        score_by_mode[mode] = {
            pair_id: float(score)
            for pair_id, score in zip(ordered_pair_ids, values, strict=True)
        }
        del inferencer

    benchmark_texts = [
        [
            str(headlines[pair["a_id"]]["title_clean"]),
            str(headlines[pair["b_id"]]["title_clean"]),
        ]
        for pair in candidates[:latency_pairs]
    ]
    latency = {}
    for mode, quantized in (("fp32", False), ("dynamic_int8", True)):
        started = perf_counter()
        result = measure_inference_latency(
            benchmark_texts,
            batch_size=batch_size,
            repeats=latency_repeats,
            model_name_or_path=model_path,
            quantized=quantized,
            max_length=max_length,
        )
        result["measured_seconds"] = float(perf_counter() - started)
        result["within_10_minute_budget"] = result["median_seconds"] <= 600.0
        latency[mode] = result

    validation_labels = [int(pair["label"]) for pair in validation_pairs]
    test_labels = [int(pair["label"]) for pair in test_pairs]
    validation_ids = [str(pair["pair_id"]) for pair in validation_pairs]
    test_ids = [str(pair["pair_id"]) for pair in test_pairs]
    validation_fp32 = [score_by_mode["fp32"][pair_id] for pair_id in validation_ids]
    validation_int8 = [score_by_mode["dynamic_int8"][pair_id] for pair_id in validation_ids]
    test_fp32 = [score_by_mode["fp32"][pair_id] for pair_id in test_ids]
    test_int8 = [score_by_mode["dynamic_int8"][pair_id] for pair_id in test_ids]
    test_groups = _story_groups(test_pairs, story_by_headline)
    fp32_quality = pair_metrics(test_labels, test_fp32)
    int8_quality = pair_metrics(test_labels, test_int8)
    fp32_threshold = tune_cosine_threshold(validation_labels, validation_fp32)[0]
    int8_threshold = tune_cosine_threshold(validation_labels, validation_int8)[0]
    fp32_decisions = [score >= fp32_threshold for score in test_fp32]
    int8_decisions = [score >= fp32_threshold for score in test_int8]
    report = {
        "model_version": "phase6-cross-encoder-seed",
        "model_path": str(model_path),
        "device": "cpu",
        "latency_budget_seconds": 600,
        "latency_per_5000_candidates": latency,
        "quality": {
            "n_validation_pairs": len(validation_pairs),
            "n_group_test_pairs": len(test_pairs),
            "fp32_group_test_average_precision": fp32_quality["average_precision"],
            "dynamic_int8_group_test_average_precision": int8_quality["average_precision"],
            "average_precision_difference_int8_minus_fp32": (
                int8_quality["average_precision"] - fp32_quality["average_precision"]
            ),
            "average_precision_difference_ci_95": (
                bootstrap_average_precision_difference_by_story(
                    test_labels,
                    test_fp32,
                    test_int8,
                    test_groups,
                    n_bootstrap=n_bootstrap,
                    seed=seed,
                )["ci_95"]
            ),
            "group_test_score_mae": float(
                np.mean(np.abs(np.asarray(test_fp32) - np.asarray(test_int8)))
            ),
            "group_test_score_max_absolute_error": float(
                np.max(np.abs(np.asarray(test_fp32) - np.asarray(test_int8)))
            ),
            "group_test_decision_disagreement_at_fp32_validation_threshold": float(
                np.mean(np.asarray(fp32_decisions) != np.asarray(int8_decisions))
            ),
            "fp32_validation_threshold": float(fp32_threshold),
            "dynamic_int8_validation_threshold": float(int8_threshold),
            "dynamic_int8_group_test_f1_at_its_validation_threshold": pair_metrics(
                test_labels,
                test_int8,
                int8_threshold,
            )["f1"],
        },
        "n_validation_candidates": len(candidate_partitions["validation"]),
        "n_group_test_candidates": len(candidate_partitions["group_test"]),
        "latency_sample_source": "first candidate rows in blocking_candidates.jsonl",
        "latency_sample_pairs": latency_pairs,
        "latency_repeats": latency_repeats,
        "batch_size": batch_size,
        "max_length": max_length,
        "n_bootstrap": n_bootstrap,
    }

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    candidate_scores_path = destination / "phase6_candidate_scores.jsonl"
    with candidate_scores_path.open("w", encoding="utf-8") as stream:
        for partition, partition_pairs in candidate_partitions.items():
            for pair in partition_pairs:
                pair_id = make_pair_id(pair["a_id"], pair["b_id"])
                stream.write(json.dumps({
                    "partition": partition,
                    "pair_id": pair_id,
                    "cross_encoder_score_fp32": score_by_mode["fp32"][pair_id],
                    "cross_encoder_score_int8": score_by_mode["dynamic_int8"][pair_id],
                }) + "\n")
    report["candidate_scores_path"] = str(candidate_scores_path)
    (destination / "phase6_inference_benchmark.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    return report
