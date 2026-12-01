import argparse
from pathlib import Path
from typing import Any


def stub_command(name: str):
    def run(_args: argparse.Namespace) -> int:
        print(f"{name}: scaffold")
        return 0
    return run


def run_embed_command(args: argparse.Namespace) -> int:
    import json

    import numpy as np

    from hst.config import load_settings
    from hst.embed import encode_titles
    from hst.publish import read_headlines
    from hst.window import headlines_in_window

    settings = load_settings(args.settings)
    records = headlines_in_window(read_headlines(args.data_dir), settings["window_hours"])
    english = [record for record in records if record["lang"] == "en"]
    titles = [record["title_clean"] for record in english]
    embeddings = encode_titles(titles, args.cache)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, embeddings)
    Path(args.output + ".ids.json").write_text(
        json.dumps([record["id"] for record in english]),
        encoding="utf-8",
    )
    print(f"embed: encoded {len(titles)} English headlines")
    return 0


def run_cluster_command(args: argparse.Namespace) -> int:
    import json
    from datetime import datetime

    from hst.blocking import find_candidates
    from hst.cluster import cluster_headlines
    from hst.config import load_settings
    from hst.embed import load_embeddings
    from hst.health import update_clustering_health
    from hst.publish import read_headlines
    from hst.tracking import track_clusters

    settings = load_settings(args.settings)
    embedding_ids = json.loads(
        Path(f"{args.embeddings}.ids.json").read_text(encoding="utf-8")
    )
    records_by_id = {
        record["id"]: record
        for record in read_headlines(args.data_dir)
        if record["lang"] == "en"
    }
    missing_ids = [headline_id for headline_id in embedding_ids if headline_id not in records_by_id]
    if missing_ids:
        raise ValueError(f"{len(missing_ids)} embedded headlines are missing from storage")
    english = [records_by_id[headline_id] for headline_id in embedding_ids]
    ids = embedding_ids
    embeddings = load_embeddings(ids, args.embeddings)
    timestamps = [
        datetime.fromisoformat(
            (record["published_at"] or record["first_seen_at"]).replace("Z", "+00:00")
        )
        for record in english
    ]
    candidates = find_candidates(
        embeddings,
        timestamps,
        ids,
        k=settings["blocking_k"],
        window_hours=settings["window_hours"],
    )
    tau_cluster = settings.get("tau_cluster")
    clusters = cluster_headlines(
        ids,
        candidates,
        float(tau_cluster if tau_cluster is not None else settings["tau_baseline"]),
        method=getattr(args, "method", "average"),
    )
    tracked, _state = track_clusters(
        clusters,
        args.state,
        settings["id_match_min_jaccard"],
        death_hours=settings["story_death_hours"],
        first_seen_by_id={record["id"]: record["first_seen_at"] for record in english},
    )
    health_path = Path(args.data_dir) / "state" / "health.json"
    if health_path.exists():
        update_clustering_health(args.data_dir, clusters, _state["id_persistence"])
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        json.dumps({
            "clusters": clusters,
            "tracked": tracked,
            "candidates": candidates,
        }),
        encoding="utf-8",
    )
    print(f"cluster: {len(clusters)} stories")
    return 0


def run_publish_command(args: argparse.Namespace) -> int:
    import json

    from hst.embed import load_embeddings
    from hst.publish import publish

    result = json.loads(Path(args.cluster_output).read_text(encoding="utf-8"))
    embedding_ids = json.loads(
        Path(f"{args.embeddings}.ids.json").read_text(encoding="utf-8")
    )
    embeddings = load_embeddings(embedding_ids, args.embeddings)
    payload = publish(
        args.data_dir,
        args.site_dir,
        result["clusters"],
        result["tracked"],
        embeddings,
        embedding_ids=embedding_ids,
    )
    print(f"publish: {payload['n_stories']} stories")
    return 0


def run_replay_command(args: argparse.Namespace) -> int:
    import json

    from hst.replay import replay

    result = replay(
        args.start,
        args.end,
        args.method,
        data_dir=args.data_dir,
        output_dir=args.output,
        settings_path=args.settings,
        cache_path=args.cache,
        secondary_cache_path=args.secondary_cache,
        pairs_path=args.pairs,
        stories_path=args.stories,
        snapshot_path=args.snapshot,
        splits_path=args.splits,
        metrics_path=args.metrics,
        model_card_path=args.model_card,
        gbm_path=args.gbm,
        calibrator_path=args.calibrator,
        primary_model=args.primary_model,
        secondary_model=args.secondary_model,
    )
    metrics_path = Path(args.metrics)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    cluster_metrics = metrics.get("cluster_level")
    if not isinstance(cluster_metrics, dict):
        raise ValueError("Phase 5 cluster metrics must exist before recording replay results")
    replay_methods = cluster_metrics.setdefault("replay_stability", {})
    replay_methods[result["method"]] = {
        key: result[key]
        for key in (
            "start",
            "end",
            "method",
            "tau_cluster",
            "runtime_seconds",
            "mean_n_stories",
            "id_persistence_mean",
            "singleton_rate_mean",
            "aggregate_cluster_size_distribution",
        )
    }
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(
        f"replay: {len(result['hourly'])} hours "
        f"with method {result['method']} in {args.output} "
        f"({result['runtime_seconds']:.1f}s)"
    )
    return 0


def run_eval_cluster_command(args: argparse.Namespace) -> int:
    import json

    import yaml

    from hst.cluster import export_chaining_cases
    from hst.config import load_settings
    from hst.embed import encode_titles
    from hst.eval.phase5 import evaluate_phase5
    from hst.eval.run_eval import update_metrics_file
    from hst.labeling.io import read_jsonl
    from hst.schemas import BlockingCandidate, HeadlineRecord, PairLabel, StoryLabel

    stories = read_jsonl(args.stories, StoryLabel)
    snapshot = read_jsonl(args.snapshot, HeadlineRecord)
    candidates = read_jsonl(args.candidates, BlockingCandidate)
    split_payload = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    settings = load_settings(args.settings)
    headline_ids = [headline["id"] for headline in snapshot]
    titles = [headline["title_clean"] for headline in snapshot]
    primary_matrix = encode_titles(
        titles,
        args.embedding_cache,
        model_name=args.primary_model,
    )
    secondary_matrix = encode_titles(
        titles,
        args.secondary_embedding_cache,
        model_name=args.secondary_model,
    )
    primary_embeddings = dict(zip(headline_ids, primary_matrix, strict=True))
    secondary_embeddings = dict(zip(headline_ids, secondary_matrix, strict=True))
    model_card = json.loads(Path(args.model_card).read_text(encoding="utf-8"))
    result = evaluate_phase5(
        read_jsonl(args.pairs, PairLabel),
        stories,
        snapshot,
        candidates,
        split_payload,
        model_card,
        primary_embeddings,
        secondary_embeddings,
        n_bootstrap=args.bootstrap,
        seed=1337,
    )
    tau = float(result["tau_cluster"])
    story_by_headline = {
        headline_id: story["story_id"]
        for story in stories
        for headline_id in story["headline_ids"]
    }
    all_snapshot_ids = [
        headline_id for headline_id in headline_ids
        if headline_id in story_by_headline
    ]
    all_snapshot_id_set = set(all_snapshot_ids)
    all_candidates = [
        candidate
        for candidate in candidates
        if candidate["a_id"] in all_snapshot_id_set
        and candidate["b_id"] in all_snapshot_id_set
    ]
    chaining_cases = export_chaining_cases(
        all_snapshot_ids,
        all_candidates,
        float(settings["tau_baseline"]),
        args.chaining,
        story_by_headline,
        headlines={headline["id"]: headline for headline in snapshot},
    )
    result["chaining_cases"] = {
        "path": str(args.chaining),
        "n": len(chaining_cases),
        "method": "single_vs_average_cosine",
        "tau_baseline": float(settings["tau_baseline"]),
    }
    update_metrics_file(args.metrics, "cluster_level", result)
    settings_path = Path(args.settings)
    settings = yaml.safe_load(settings_path.read_text(encoding="utf-8")) or {}
    settings["tau_cluster"] = tau
    settings_path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    card_path = Path(args.model_card)
    model_card["tau_cluster"] = tau
    model_card["cluster_level"] = result
    card_path.write_text(json.dumps(model_card, indent=2) + "\n", encoding="utf-8")
    print(
        f"eval cluster: tau_cluster={tau:.6f}; "
        f"group test={result['n_group_test_headlines']} headlines; "
        f"temporal holdout={result['n_temporal_holdout_headlines']} headlines; "
        f"{len(chaining_cases)} chaining cases"
    )
    return 0


def run_labeling_snapshot_command(args: argparse.Namespace) -> int:
    from datetime import date

    from hst.labeling.io import write_jsonl
    from hst.labeling.snapshot import select_snapshot
    from hst.publish import read_headlines
    from hst.schemas import HeadlineRecord

    selected = select_snapshot(
        read_headlines(args.data_dir),
        date.fromisoformat(args.start),
        date.fromisoformat(args.end),
        limit=args.limit,
    )
    write_jsonl(args.output, selected, HeadlineRecord)
    print(f"labeling snapshot: wrote {len(selected)} headlines to {args.output}")
    return 0


def run_labeling_seed_command(args: argparse.Namespace) -> int:
    from hst.config import load_settings
    from hst.labeling.io import read_jsonl, write_jsonl
    from hst.labeling.seed import seed_stories
    from hst.schemas import BlockingCandidate, HeadlineRecord, StoryLabel

    settings = load_settings(args.settings)
    headlines = read_jsonl(args.snapshot, HeadlineRecord)
    stories, candidates = seed_stories(
        headlines,
        str(Path(args.cache).expanduser()),
        k=settings["blocking_k"],
        window_hours=settings["window_hours"],
        tau=settings["tau_baseline"],
    )
    write_jsonl(args.stories, stories, StoryLabel)
    write_jsonl(args.candidates, candidates, BlockingCandidate)
    print(
        f"labeling seed: wrote {len(stories)} stories and "
        f"{len(candidates)} blocking candidates"
    )
    return 0


def run_labeling_export_command(args: argparse.Namespace) -> int:
    from hst.labeling.export import export_story_pairs
    from hst.labeling.io import read_jsonl, write_jsonl
    from hst.schemas import HeadlineRecord, PairLabel, StoryLabel

    headlines = read_jsonl(args.snapshot, HeadlineRecord)
    stories = read_jsonl(args.stories, StoryLabel)
    candidates = read_jsonl(args.candidates)
    pairs = export_story_pairs(
        stories,
        candidates,
        [headline["id"] for headline in headlines],
    )
    write_jsonl(args.output, pairs, PairLabel)
    print(f"labeling export: wrote {len(pairs)} pairs to {args.output}")
    return 0


def run_labeling_agreement_sample_command(args: argparse.Namespace) -> int:
    from hst.eval.agreement import sample_agreement_pairs
    from hst.labeling.io import read_jsonl, write_jsonl
    from hst.schemas import AgreementRelabel, BlockingCandidate, PairLabel

    pairs = read_jsonl(args.pairs, PairLabel)
    candidates = read_jsonl(args.candidates, BlockingCandidate)
    excluded_pair_ids = set()
    if args.exclude:
        excluded_pair_ids = {
            relabel["pair_id"]
            for relabel in read_jsonl(args.exclude, AgreementRelabel)
        }
    relabels = sample_agreement_pairs(
        pairs,
        candidates,
        per_class=args.per_class,
        seed=args.seed,
        exclude_pair_ids=excluded_pair_ids,
    )
    write_jsonl(args.output, relabels, AgreementRelabel)
    print(
        f"labeling agreement-sample: wrote {len(relabels)} blank relabels "
        f"using seed {args.seed}"
    )
    return 0


def run_eval_agreement_command(args: argparse.Namespace) -> int:
    from hst.eval.agreement import agreement_metrics, write_disagreements
    from hst.eval.run_eval import update_metrics_file
    from hst.labeling.io import read_jsonl
    from hst.schemas import AgreementRelabel, PairLabel

    pairs = read_jsonl(args.pairs, PairLabel)
    relabels = read_jsonl(args.relabels, AgreementRelabel)
    result = agreement_metrics(pairs, relabels, n_bootstrap=args.bootstrap)
    write_disagreements(args.disagreements_csv, pairs, relabels)
    update_metrics_file(args.metrics, "agreement", result)
    print(
        f"eval agreement: raw agreement {result['raw_agreement']:.3f}; "
        f"Cohen's kappa {result['cohens_kappa']}"
    )
    return 0


def run_eval_blocking_recall_command(args: argparse.Namespace) -> int:
    from hst.eval.run_eval import blocking_recall_metrics, update_metrics_file
    from hst.labeling.io import read_jsonl
    from hst.schemas import BlockingCandidate, StoryLabel

    stories = read_jsonl(args.stories, StoryLabel)
    candidates = read_jsonl(args.candidates, BlockingCandidate)
    result = blocking_recall_metrics(
        stories,
        candidates,
        n_bootstrap=args.bootstrap,
    )
    update_metrics_file(args.metrics, "blocking_recall", result)
    print(
        f"eval blocking-recall: {result['value']:.3f} "
        f"(95% CI {result['ci_95'][0]:.3f}-{result['ci_95'][1]:.3f})"
    )
    return 0


def run_eval_pair_command(args: argparse.Namespace) -> int:
    import json
    import platform
    import sys
    from datetime import UTC, datetime
    from hashlib import sha256
    from importlib.metadata import version
    from pathlib import Path

    from hst.embed import encode_titles
    from hst.eval.pair import (
        feature_ablation_report,
        fit_and_evaluate_split,
        make_temporal_train_validation,
        metric_report,
        validate_pair_partitions,
    )
    from hst.eval.run_eval import export_pair_errors, update_metrics_file
    from hst.features import FEATURE_GROUPS, FEATURE_NAMES
    from hst.labeling.io import read_jsonl
    from hst.models.calibrate import reliability_diagram
    from hst.models.gbm import mean_absolute_feature_importance
    from hst.schemas import AgreementRelabel, HeadlineRecord, PairLabel, StoryLabel

    pairs = read_jsonl(args.pairs, PairLabel)
    headlines = {
        row["id"]: row
        for row in read_jsonl(args.snapshot, HeadlineRecord)
    }
    stories = read_jsonl(args.stories, StoryLabel)
    story_by_headline = {}
    for story in stories:
        for headline_id in story["headline_ids"]:
            story_by_headline[headline_id] = story["story_id"]

    headline_ids = sorted(headlines)
    titles = [headlines[headline_id]["title_clean"] for headline_id in headline_ids]
    primary_matrix = encode_titles(
        titles,
        args.embedding_cache,
        model_name=args.primary_model,
    )
    secondary_matrix = encode_titles(
        titles,
        args.secondary_embedding_cache,
        model_name=args.secondary_model,
    )
    if len(primary_matrix) != len(headline_ids) or len(secondary_matrix) != len(headline_ids):
        raise ValueError("embedding count must match the headline snapshot")
    minilm_embeddings = dict(zip(headline_ids, primary_matrix, strict=True))
    secondary_embeddings = dict(zip(headline_ids, secondary_matrix, strict=True))

    split_payload = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    group = split_payload["group"]
    pairs_by_id = {pair["pair_id"]: pair for pair in pairs}
    validate_pair_partitions(pairs_by_id, split_payload, story_by_headline)
    train_ids = set(group["train_pair_ids"])
    validation_ids = set(group["validation_pair_ids"])
    test_ids = set(group["test_pair_ids"])
    def split_pairs(pair_ids: set[str]) -> list[dict[str, Any]]:
        missing_ids = pair_ids - set(pairs_by_id)
        if missing_ids:
            raise ValueError(f"fixed split references missing pair IDs: {sorted(missing_ids)[:5]}")
        return [pairs_by_id[pair_id] for pair_id in sorted(pair_ids)]

    train_pairs = split_pairs(train_ids)
    validation_pairs = split_pairs(validation_ids)
    test_pairs = split_pairs(test_ids)
    group_bundle = fit_and_evaluate_split(
        train_pairs,
        validation_pairs,
        test_pairs,
        headlines,
        story_by_headline,
        minilm_embeddings,
        secondary_embeddings,
        n_trials=args.trials,
        n_bootstrap=args.bootstrap,
    )

    temporal = split_payload["temporal"]
    temporal_train, temporal_validation, temporal_train_excluded = (
        make_temporal_train_validation(
            pairs,
            story_by_headline,
            set(temporal["train_pair_ids"]),
            set(temporal["train_story_ids"]),
            seed=1337,
        )
    )
    temporal_test_pairs = split_pairs(set(temporal["test_pair_ids"]))
    temporal_bundle = fit_and_evaluate_split(
        temporal_train,
        temporal_validation,
        temporal_test_pairs,
        headlines,
        story_by_headline,
        minilm_embeddings,
        secondary_embeddings,
        n_trials=args.trials,
        n_bootstrap=args.bootstrap,
        seed=1337,
    )

    gold_labels = {pair["pair_id"]: pair["label"] for pair in pairs}
    relabels = read_jsonl(args.relabels, AgreementRelabel)
    disagreement_ids = {
        row["pair_id"]
        for row in relabels
        if row["pair_id"] in gold_labels
        and (row["ambiguous"] or (
            row["label"] is not None and row["label"] != gold_labels[row["pair_id"]]
        ))
    }

    def clean_subset(
        evaluation_pairs: list[dict[str, Any]],
        bundle: dict[str, Any],
    ) -> dict[str, Any]:
        indices = [
            index
            for index, pair in enumerate(evaluation_pairs)
            if not pair["ambiguous"] and pair["pair_id"] not in disagreement_ids
        ]
        if not indices:
            raise ValueError("clean evaluation subset is empty")
        clean_y = [bundle["evaluation_y"][index] for index in indices]
        clean_groups = [bundle["evaluation_groups"][index] for index in indices]
        result = {
            "n": len(indices),
            "excluded_ambiguous": sum(pair["ambiguous"] for pair in evaluation_pairs),
            "excluded_owner_disagreements": sum(
                pair["pair_id"] in disagreement_ids for pair in evaluation_pairs
            ),
            "methods": {},
        }
        for name, scores in bundle["evaluation_scores"].items():
            result["methods"][name] = metric_report(
                clean_y,
                [scores[index] for index in indices],
                clean_groups,
                bundle["thresholds"][name],
                n_bootstrap=args.bootstrap,
                seed=1337,
            )
        return result

    group_test = {
        "n": len(test_pairs),
        "validation_thresholds": group_bundle["thresholds"],
        "selected_logistic_class_weight": group_bundle["selected_logistic"],
        "methods": group_bundle["methods"],
        "clean_subset": clean_subset(test_pairs, group_bundle),
        "lightgbm_grouped_cv": group_bundle["search"],
    }
    temporal_test = {
        "n": len(temporal_test_pairs),
        "cutoff": temporal["cutoff"],
        "test_period_start": temporal["test_period_start"],
        "validation_thresholds": temporal_bundle["thresholds"],
        "selected_logistic_class_weight": temporal_bundle["selected_logistic"],
        "methods": temporal_bundle["methods"],
        "clean_subset": clean_subset(temporal_test_pairs, temporal_bundle),
        "lightgbm_grouped_cv": temporal_bundle["search"],
        "n_temporal_training_pairs": len(temporal_train),
        "n_temporal_validation_pairs": len(temporal_validation),
        "n_temporal_training_pairs_excluded_at_validation_boundary": len(
            temporal_train_excluded
        ),
    }

    ablations = feature_ablation_report(
        group_bundle["evaluation_scores_raw_gbm"],
        group_bundle["evaluation_y"],
        group_bundle["evaluation_groups"],
        group_bundle["train_x"],
        group_bundle["evaluation_x"],
        [pair["label"] for pair in train_pairs],
        group_bundle["search"]["best_parameters"],
        n_bootstrap=args.bootstrap,
        seed=1337,
    )
    feature_importance = mean_absolute_feature_importance(
        group_bundle["lightgbm_model"],
        group_bundle["evaluation_x"],
        FEATURE_NAMES,
    )

    result = {
        "model_version": "phase4-gbm-v1",
        "group_test": group_test,
        "temporal_holdout": temporal_test,
        "feature_importance": feature_importance,
        "n": len(test_pairs),
        "seed": 1337,
    }
    update_metrics_file(args.metrics, "pair_level", result)
    update_metrics_file(args.metrics, "ablations", {
        "model_version": "phase4-gbm-v1",
        "group_test": ablations,
    })
    update_metrics_file(args.metrics, "calibration", {
        "model_version": "phase4-gbm-v1",
        "group_test": reliability_diagram(
            group_bundle["evaluation_y"],
            group_bundle["evaluation_scores"]["lightgbm_calibrated"],
        ),
        "temporal_holdout": reliability_diagram(
            temporal_bundle["evaluation_y"],
            temporal_bundle["evaluation_scores"]["lightgbm_calibrated"],
        ),
    })
    group_bundle["calibrator"].save(args.calibrator)
    export_pair_errors(
        test_pairs,
        headlines,
        group_bundle["evaluation_scores"]["lightgbm_calibrated"],
        args.errors,
        threshold=group_bundle["thresholds"]["lightgbm_calibrated"],
    )
    group_bundle["lightgbm_model"].save(args.gbm)
    split_hash = sha256(Path(args.splits).read_bytes()).hexdigest()
    training_payload = json.dumps(
        sorted(
            (pair["pair_id"], pair["label"])
            for pair in train_pairs
        ),
        separators=(",", ":"),
    ).encode("utf-8")
    model_card = {
        "model_version": "phase4-gbm-v1",
        "training_date": datetime.now(UTC).isoformat(),
        "training_data_hash": sha256(training_payload).hexdigest(),
        "snapshot_hash": sha256(Path(args.snapshot).read_bytes()).hexdigest(),
        "split_file_hash": split_hash,
        "feature_list": FEATURE_NAMES,
        "feature_groups": {name: list(names) for name, names in FEATURE_GROUPS.items()},
        "embedding_models": {
            "primary": args.primary_model,
            "secondary": args.secondary_model,
        },
        "training_protocol": {
            "grouped_random_search_trials": args.trials,
            "grouped_cv_folds": group_bundle["search"]["folds"],
            "class_weight_comparison": group_bundle["search"]["class_weight_comparison"],
            "selected_parameters": group_bundle["search"]["best_parameters"],
        },
        "metrics": result,
        "seed": 1337,
        "library_versions": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "packages": {
                package: version(package)
                for package in (
                    "numpy",
                    "scipy",
                    "scikit-learn",
                    "lightgbm",
                    "shap",
                    "spacy",
                    "en-core-web-sm",
                    "sentence-transformers",
                )
            },
        },
    }
    card_path = Path(args.model_card)
    card_path.parent.mkdir(parents=True, exist_ok=True)
    card_path.write_text(json.dumps(model_card, indent=2) + "\n", encoding="utf-8")
    print(
        f"eval pair: {len(test_pairs)} group-test pairs, "
        f"{len(temporal_test_pairs)} temporal-test pairs"
    )
    return 0


def run_eval_splits_command(args: argparse.Namespace) -> int:
    import json
    from datetime import date

    from hst.eval.splits import group_split, phase4_splits, temporal_split
    from hst.labeling.io import read_jsonl
    from hst.schemas import HeadlineRecord, PairLabel, StoryLabel

    pairs = read_jsonl(args.pairs, PairLabel)
    if args.mode in ("group", "phase4"):
        stories = read_jsonl(args.stories, StoryLabel)
        story_by_headline = {}
        for story in stories:
            for headline_id in story["headline_ids"]:
                if headline_id in story_by_headline:
                    raise ValueError(f"headline {headline_id} appears in multiple story labels")
                story_by_headline[headline_id] = story["story_id"]
        if args.mode == "phase4":
            headlines = read_jsonl(args.snapshot, HeadlineRecord)
            headline_times = {
                headline["id"]: headline["published_at"] or headline["first_seen_at"]
                for headline in headlines
            }
            cutoff = date.fromisoformat(args.cutoff) if args.cutoff else None
            split = phase4_splits(
                pairs,
                story_by_headline,
                headline_times,
                validation_fraction=args.validation_fraction,
                test_fraction=args.test_fraction,
                seed=args.seed,
                cutoff=cutoff,
            )
        else:
            split = group_split(
                pairs,
                story_by_headline,
                test_fraction=args.test_fraction,
            )
    else:
        if not args.cutoff:
            raise ValueError("--cutoff is required when --mode temporal")
        headlines = read_jsonl(args.snapshot, HeadlineRecord)
        headline_times = {
            headline["id"]: headline["published_at"] or headline["first_seen_at"]
            for headline in headlines
        }
        split = temporal_split(pairs, headline_times, date.fromisoformat(args.cutoff))
    if args.mode == "phase4":
        group = split["group"]
        temporal = split["temporal"]
        result = {
            "mode": "phase4",
            "seed": split["seed"],
            "group": {
                "story_assignment": group["story_assignment"],
                "train_pair_ids": [pair["pair_id"] for pair in group["train"]],
                "validation_pair_ids": [
                    pair["pair_id"] for pair in group["validation"]
                ],
                "test_pair_ids": [pair["pair_id"] for pair in group["test"]],
                "excluded_pair_ids": [pair["pair_id"] for pair in group["excluded"]],
                "train_story_ids": group["train_story_ids"],
                "validation_story_ids": group["validation_story_ids"],
                "test_story_ids": group["test_story_ids"],
            },
            "temporal": {
                "cutoff": temporal["cutoff"],
                "test_period_start": temporal["test_period_start"],
                "story_assignment": temporal["story_assignment"],
                "train_pair_ids": [pair["pair_id"] for pair in temporal["train"]],
                "test_pair_ids": [pair["pair_id"] for pair in temporal["test"]],
                "excluded_pair_ids": [
                    pair["pair_id"] for pair in temporal["excluded"]
                ],
                "train_story_ids": temporal["train_story_ids"],
                "test_story_ids": temporal["test_story_ids"],
                "excluded_story_ids": temporal["excluded_story_ids"],
            },
        }
    else:
        result = {
            "mode": args.mode,
            "train_pair_ids": [pair["pair_id"] for pair in split["train"]],
            "test_pair_ids": [pair["pair_id"] for pair in split["test"]],
            "excluded_pair_ids": [pair["pair_id"] for pair in split["excluded"]],
        }
        if args.mode == "group":
            result["train_story_ids"] = split["train_story_ids"]
            result["test_story_ids"] = split["test_story_ids"]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.mode == "phase4":
        print(
            "eval splits: "
            f"group {len(result['group']['train_pair_ids'])} train, "
            f"{len(result['group']['validation_pair_ids'])} validation, "
            f"{len(result['group']['test_pair_ids'])} test, "
            f"{len(result['group']['excluded_pair_ids'])} excluded; "
            f"temporal {len(result['temporal']['train_pair_ids'])} train, "
            f"{len(result['temporal']['test_pair_ids'])} test, "
            f"{len(result['temporal']['excluded_pair_ids'])} excluded "
            f"(cutoff {result['temporal']['cutoff']})"
        )
    else:
        print(
            f"eval splits: {len(result['train_pair_ids'])} train, "
            f"{len(result['test_pair_ids'])} test, {len(result['excluded_pair_ids'])} excluded"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m hst")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("ingest", "embed", "cluster", "publish"):
        subparser = subparsers.add_parser(name)
        subparser.set_defaults(handler=stub_command(name))
    ingest_parser = subparsers.choices["ingest"]
    ingest_parser.add_argument("--prune", action="store_true")
    ingest_parser.add_argument("--data-dir", default="data")
    ingest_parser.add_argument("--sources", default="config/sources.yaml")
    ingest_parser.add_argument("--settings", default="config/settings.yaml")
    ingest_parser.set_defaults(handler=run_ingest_command)
    embed_parser = subparsers.choices["embed"]
    embed_parser.add_argument("--data-dir", default="data")
    embed_parser.add_argument("--cache", default="data/state/embedding_cache.json")
    embed_parser.add_argument("--output", default="data/state/embeddings.npy")
    embed_parser.add_argument("--settings", default="config/settings.yaml")
    embed_parser.set_defaults(handler=run_embed_command)
    cluster_parser = subparsers.choices["cluster"]
    cluster_parser.add_argument("--data-dir", default="data")
    cluster_parser.add_argument("--embeddings", default="data/state/embeddings.npy")
    cluster_parser.add_argument("--state", default="data/state/stories_state.json")
    cluster_parser.add_argument("--settings", default="config/settings.yaml")
    cluster_parser.add_argument("--output", default="data/state/clusters.json")
    cluster_parser.add_argument(
        "--method",
        choices=("single", "average", "complete"),
        default="average",
    )
    cluster_parser.set_defaults(handler=run_cluster_command)
    publish_parser = subparsers.choices["publish"]
    publish_parser.add_argument("--data-dir", default="data")
    publish_parser.add_argument("--embeddings", default="data/state/embeddings.npy")
    publish_parser.add_argument("--cluster-output", default="data/state/clusters.json")
    publish_parser.add_argument("--site-dir", default="site")
    publish_parser.set_defaults(handler=run_publish_command)
    replay_parser = subparsers.add_parser("replay")
    replay_parser.add_argument("--start", required=True)
    replay_parser.add_argument("--end", required=True)
    replay_parser.add_argument("--method", required=True)
    replay_parser.add_argument("--data-dir", default="data")
    replay_parser.add_argument("--output", default="scratch/replay")
    replay_parser.add_argument("--settings", default="config/settings.yaml")
    replay_parser.add_argument("--cache", default="~/.cache/hst/embedding-cache.json")
    replay_parser.add_argument("--secondary-cache", default="~/.cache/hst/phase4-secondary.json")
    replay_parser.add_argument("--pairs", default="eval/gold/pairs.jsonl")
    replay_parser.add_argument("--stories", default="eval/gold/stories.jsonl")
    replay_parser.add_argument("--snapshot", default="eval/gold/headlines_snapshot.jsonl")
    replay_parser.add_argument("--splits", default="eval/gold/splits.json")
    replay_parser.add_argument("--metrics", default="eval/gold/metrics.json")
    replay_parser.add_argument("--model-card", default="models/model_card.json")
    replay_parser.add_argument("--gbm", default="models/gbm.txt")
    replay_parser.add_argument("--calibrator", default="models/calibrator.json")
    replay_parser.add_argument(
        "--primary-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    replay_parser.add_argument(
        "--secondary-model",
        default="sentence-transformers/paraphrase-MiniLM-L3-v2",
    )
    replay_parser.set_defaults(handler=run_replay_command)

    labeling_parser = subparsers.add_parser("labeling")
    labeling_subparsers = labeling_parser.add_subparsers(
        dest="labeling_command",
        required=True,
    )
    snapshot_parser = labeling_subparsers.add_parser("snapshot")
    snapshot_parser.add_argument("--start", required=True, help="inclusive UTC date, YYYY-MM-DD")
    snapshot_parser.add_argument("--end", required=True, help="inclusive UTC date, YYYY-MM-DD")
    snapshot_parser.add_argument("--data-dir", default="data")
    snapshot_parser.add_argument("--output", default="eval/gold/headlines_snapshot.jsonl")
    snapshot_parser.add_argument("--limit", type=int, default=1000)
    snapshot_parser.set_defaults(handler=run_labeling_snapshot_command)
    seed_parser = labeling_subparsers.add_parser("seed")
    seed_parser.add_argument("--snapshot", default="eval/gold/headlines_snapshot.jsonl")
    seed_parser.add_argument("--settings", default="config/settings.yaml")
    seed_parser.add_argument("--cache", default="~/.cache/hst/embedding-cache.json")
    seed_parser.add_argument("--stories", default="eval/gold/stories_seed.jsonl")
    seed_parser.add_argument("--candidates", default="eval/gold/blocking_candidates.jsonl")
    seed_parser.set_defaults(handler=run_labeling_seed_command)
    export_parser = labeling_subparsers.add_parser("export")
    export_parser.add_argument("--snapshot", default="eval/gold/headlines_snapshot.jsonl")
    export_parser.add_argument("--stories", default="eval/gold/stories.jsonl")
    export_parser.add_argument("--candidates", default="eval/gold/blocking_candidates.jsonl")
    export_parser.add_argument("--output", default="eval/gold/pairs.jsonl")
    export_parser.set_defaults(handler=run_labeling_export_command)
    agreement_sample_parser = labeling_subparsers.add_parser("agreement-sample")
    agreement_sample_parser.add_argument("--pairs", default="eval/gold/pairs.jsonl")
    agreement_sample_parser.add_argument(
        "--candidates",
        default="eval/gold/blocking_candidates.jsonl",
    )
    agreement_sample_parser.add_argument("--output", default="eval/gold/agreement_relabel.jsonl")
    agreement_sample_parser.add_argument("--per-class", type=int, default=50)
    agreement_sample_parser.add_argument("--seed", type=int, default=1337)
    agreement_sample_parser.add_argument(
        "--exclude",
        help="agreement relabel JSONL whose pair IDs must not be sampled again",
    )
    agreement_sample_parser.set_defaults(handler=run_labeling_agreement_sample_command)

    eval_parser = subparsers.add_parser("eval")
    eval_subparsers = eval_parser.add_subparsers(dest="eval_command", required=True)
    agreement_parser = eval_subparsers.add_parser("agreement")
    agreement_parser.add_argument("--pairs", default="eval/gold/pairs.jsonl")
    agreement_parser.add_argument(
        "--relabels",
        default="eval/gold/agreement_relabel.jsonl",
    )
    agreement_parser.add_argument("--metrics", default="eval/gold/metrics.json")
    agreement_parser.add_argument(
        "--disagreements-csv",
        default="eval/gold/disagreements.csv",
    )
    agreement_parser.add_argument("--bootstrap", type=int, default=2000)
    agreement_parser.set_defaults(handler=run_eval_agreement_command)
    pair_parser = eval_subparsers.add_parser("pair")
    pair_parser.add_argument("--pairs", default="eval/gold/pairs.jsonl")
    pair_parser.add_argument("--stories", default="eval/gold/stories.jsonl")
    pair_parser.add_argument("--snapshot", default="eval/gold/headlines_snapshot.jsonl")
    pair_parser.add_argument("--splits", default="eval/gold/splits.json")
    pair_parser.add_argument("--relabels", default="eval/gold/agreement_relabel.jsonl")
    pair_parser.add_argument("--metrics", default="eval/gold/metrics.json")
    pair_parser.add_argument("--bootstrap", type=int, default=2000)
    pair_parser.add_argument("--trials", type=int, default=12)
    pair_parser.add_argument(
        "--embedding-cache",
        default="~/.cache/hst/phase4-minilm.json",
    )
    pair_parser.add_argument(
        "--secondary-embedding-cache",
        default="~/.cache/hst/phase4-secondary.json",
    )
    pair_parser.add_argument(
        "--primary-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    pair_parser.add_argument(
        "--secondary-model",
        default="sentence-transformers/paraphrase-MiniLM-L3-v2",
    )
    pair_parser.add_argument("--gbm", default="models/gbm.txt")
    pair_parser.add_argument("--calibrator", default="models/calibrator.json")
    pair_parser.add_argument("--errors", default="eval/errors.csv")
    pair_parser.add_argument("--model-card", default="models/model_card.json")
    pair_parser.set_defaults(handler=run_eval_pair_command)
    cluster_eval_parser = eval_subparsers.add_parser("cluster")
    cluster_eval_parser.add_argument("--stories", default="eval/gold/stories.jsonl")
    cluster_eval_parser.add_argument("--snapshot", default="eval/gold/headlines_snapshot.jsonl")
    cluster_eval_parser.add_argument("--candidates", default="eval/gold/blocking_candidates.jsonl")
    cluster_eval_parser.add_argument("--metrics", default="eval/gold/metrics.json")
    cluster_eval_parser.add_argument("--splits", default="eval/gold/splits.json")
    cluster_eval_parser.add_argument("--settings", default="config/settings.yaml")
    cluster_eval_parser.add_argument("--model-card", default="models/model_card.json")
    cluster_eval_parser.add_argument("--chaining", default="docs/figures/chaining_cases.json")
    cluster_eval_parser.add_argument("--pairs", default="eval/gold/pairs.jsonl")
    cluster_eval_parser.add_argument("--bootstrap", type=int, default=1000)
    cluster_eval_parser.add_argument(
        "--embedding-cache",
        default="~/.cache/hst/embedding-cache.json",
    )
    cluster_eval_parser.add_argument(
        "--secondary-embedding-cache",
        default="~/.cache/hst/phase4-secondary.json",
    )
    cluster_eval_parser.add_argument(
        "--primary-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    cluster_eval_parser.add_argument(
        "--secondary-model",
        default="sentence-transformers/paraphrase-MiniLM-L3-v2",
    )
    cluster_eval_parser.set_defaults(handler=run_eval_cluster_command)
    blocking_parser = eval_subparsers.add_parser("blocking-recall")
    blocking_parser.add_argument("--stories", default="eval/gold/stories.jsonl")
    blocking_parser.add_argument(
        "--candidates",
        default="eval/gold/blocking_candidates.jsonl",
    )
    blocking_parser.add_argument("--metrics", default="eval/gold/metrics.json")
    blocking_parser.add_argument("--bootstrap", type=int, default=2000)
    blocking_parser.set_defaults(handler=run_eval_blocking_recall_command)
    splits_parser = eval_subparsers.add_parser("splits")
    splits_parser.add_argument("--pairs", default="eval/gold/pairs.jsonl")
    splits_parser.add_argument("--stories", default="eval/gold/stories.jsonl")
    splits_parser.add_argument("--snapshot", default="eval/gold/headlines_snapshot.jsonl")
    splits_parser.add_argument(
        "--mode",
        choices=("group", "temporal", "phase4"),
        default="group",
    )
    splits_parser.add_argument("--test-fraction", type=float, default=0.2)
    splits_parser.add_argument("--validation-fraction", type=float, default=0.2)
    splits_parser.add_argument("--seed", type=int, default=1337)
    splits_parser.add_argument(
        "--cutoff",
        help="temporal cutoff date, YYYY-MM-DD (phase4 defaults to the latest ISO week)",
    )
    splits_parser.add_argument("--output", default="eval/gold/splits.json")
    splits_parser.set_defaults(handler=run_eval_splits_command)
    return parser


def run_ingest_command(args: argparse.Namespace) -> int:
    from hst.config import load_settings
    from hst.ingest import run_ingest

    settings = load_settings(args.settings)
    health = run_ingest(
        args.data_dir,
        args.sources,
        args.prune,
        settings["retention_days"],
    )
    print(
        f"ingest: {health['run']['n_new_headlines']} new headlines "
        f"from {health['run']['n_feeds_ok']}/{health['run']['n_feeds_total']} feeds"
    )
    return 0


def main() -> int:
    args = build_parser().parse_args()
    return args.handler(args)


if __name__ == "__main__":
    raise SystemExit(main())
