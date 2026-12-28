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
    from time import perf_counter

    from hst.blocking import find_candidates
    from hst.cluster import cluster_headlines
    from hst.config import learned_threshold, load_settings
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
    baseline_clusters = cluster_headlines(
        ids,
        candidates,
        float(tau_cluster if tau_cluster is not None else settings["tau_baseline"]),
        method=getattr(args, "method", "average"),
    )
    clusters = baseline_clusters
    learned_clusters = baseline_clusters
    fallback = False
    active_model = str(settings.get("active_model", "baseline")).lower()
    selected_model_version = "cosine-baseline"
    started = perf_counter()
    shadow = {}
    try:
        if active_model not in {"baseline", "gbm", "stacked"}:
            raise ValueError("active_model must be baseline, gbm, or stacked")
        if active_model == "stacked":
            raise RuntimeError(
                "stacked cross-encoder production artifact is not configured"
            )
        should_score_learned = active_model != "baseline"
        if active_model == "baseline":
            should_score_learned = (
                Path(getattr(args, "gbm", "models/gbm.txt")).exists()
                and Path(getattr(args, "calibrator", "models/calibrator.json")).exists()
                # The GBM rebuilds its features from the gold titles, which are not published.
                and Path(
                    getattr(args, "snapshot", "eval/gold/headlines_snapshot.jsonl")
                ).exists()
            )
        if should_score_learned:
            from hst.inference import (
                compare_shadow_partitions,
                load_gbm_candidate_scorer,
                model_version,
            )

            primary_by_id = {
                headline_id: embeddings[index].tolist()
                for index, headline_id in enumerate(ids)
            }
            score_candidates = load_gbm_candidate_scorer(
                ids,
                english,
                primary_by_id,
                gbm_path=getattr(args, "gbm", "models/gbm.txt"),
                calibrator_path=getattr(args, "calibrator", "models/calibrator.json"),
                snapshot_path=getattr(args, "snapshot", "eval/gold/headlines_snapshot.jsonl"),
                pairs_path=getattr(args, "pairs", "eval/gold/pairs.jsonl"),
                splits_path=getattr(args, "splits", "eval/gold/splits.json"),
                stories_path=getattr(args, "stories", "eval/gold/stories.jsonl"),
                primary_cache=getattr(args, "cache", "~/.cache/hst/phase4-primary.json"),
                secondary_cache=getattr(
                    args,
                    "secondary_cache",
                    "~/.cache/hst/phase4-secondary.json",
                ),
            )
            guarded = [
                pair for pair in candidates
                if pair["a_id"] in primary_by_id and pair["b_id"] in primary_by_id
            ]
            scores = score_candidates(guarded)
            learned_pairs = [
                {**pair, "probability": float(score)}
                for pair, score in zip(guarded, scores, strict=True)
            ]
            learned_clusters = cluster_headlines(
                ids,
                learned_pairs,
                learned_threshold(settings),
                method=getattr(args, "method", "average"),
            )
            fallback_seconds = (
                float(settings.get("scoring_fallback_minutes", 8)) * 60
            )
            if (perf_counter() - started) >= fallback_seconds:
                raise TimeoutError("model scoring exceeded the configured fallback budget")
            selected_model_version = model_version(
                active_model,
                getattr(args, "model_card", "models/model_card.json"),
            )
            shadow = compare_shadow_partitions(baseline_clusters, learned_clusters)
            if active_model != "baseline":
                clusters = learned_clusters
    except Exception as error:
        fallback = True
        clusters = baseline_clusters
        learned_clusters = baseline_clusters
        selected_model_version = "cosine-baseline"
        shadow = {
            "ari": 1.0,
            "n_differing_stories": 0,
            "error": f"{type(error).__name__}: {error}",
        }
    tracked, _state = track_clusters(
        clusters,
        args.state,
        settings["id_match_min_jaccard"],
        death_hours=settings["story_death_hours"],
        first_seen_by_id={record["id"]: record["first_seen_at"] for record in english},
    )
    health_path = Path(args.data_dir) / "state" / "health.json"
    if health_path.exists():
        neighbor_cosines: dict[str, list[float]] = {}
        for pair in candidates:
            cosine = float(pair["cosine"])
            neighbor_cosines.setdefault(pair["a_id"], []).append(cosine)
            neighbor_cosines.setdefault(pair["b_id"], []).append(cosine)
        sizes = [len(cluster) for cluster in clusters]
        out_of_vocabulary = None
        try:
            from hst.drift_trends import gold_training_vocabulary, out_of_vocabulary_rate

            out_of_vocabulary = out_of_vocabulary_rate(
                (record["title_clean"] for record in english),
                gold_training_vocabulary(
                    getattr(args, "snapshot", "eval/gold/headlines_snapshot.jsonl"),
                    getattr(args, "stories", "eval/gold/stories.jsonl"),
                    getattr(args, "splits", "eval/gold/splits.json"),
                ),
            )
        except Exception as error:
            print(f"cluster: out-of-vocabulary rate skipped ({type(error).__name__}: {error})")
        top_neighbor_cosines = [
            max(scores)
            for scores in neighbor_cosines.values()
            if scores
        ]
        update_clustering_health(
            args.data_dir,
            clusters,
            _state["id_persistence"],
            model_version=selected_model_version,
            fallback=fallback,
            drift_signals={
                "mean_top_neighbor_cosine": (
                    sum(top_neighbor_cosines) / len(top_neighbor_cosines)
                    if top_neighbor_cosines
                    else None
                ),
                "singleton_rate": (
                    sum(size == 1 for size in sizes) / len(sizes)
                    if sizes
                    else None
                ),
                "mean_cluster_size": sum(sizes) / len(sizes) if sizes else None,
                "out_of_vocabulary_rate": out_of_vocabulary,
                "n_headlines": len(ids),
            },
        )
        # Weekly trend lines are diagnostics: a failure here must never fail the run.
        try:
            from hst.drift_trends import update_drift_trends, window_centroid
            from hst.health import attach_drift_trends

            generated_at = json.loads(health_path.read_text(encoding="utf-8"))["generated_at"]
            trends = update_drift_trends(
                args.data_dir,
                generated_at=generated_at,
                centroid=window_centroid(embeddings),
            )
            attach_drift_trends(args.data_dir, trends)
        except Exception as error:
            print(f"cluster: drift trends skipped ({type(error).__name__}: {error})")
    if shadow:
        shadow_dir = Path(args.data_dir) / "state" / "shadow"
        shadow_dir.mkdir(parents=True, exist_ok=True)
        from datetime import UTC
        timestamp = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
        shadow_path = shadow_dir / f"{timestamp.replace(':', '-')}.json"
        shadow_payload = {
            "generated_at": timestamp,
            "model_version": selected_model_version,
            "baseline_n_clusters": len(baseline_clusters),
            "learned_n_clusters": len(learned_clusters),
            "fallback": fallback,
            **shadow,
        }
        shadow_path.write_text(json.dumps(shadow_payload, indent=2) + "\n", encoding="utf-8")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        json.dumps({
            "clusters": clusters,
            "tracked": tracked,
            "candidates": candidates,
            "model_version": selected_model_version,
            "fallback": fallback,
            "shadow": shadow,
        }),
        encoding="utf-8",
    )
    print(f"cluster: {len(clusters)} stories")
    return 0


def run_publish_command(args: argparse.Namespace) -> int:
    import json

    from hst.config import load_sources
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
        model_version=result.get("model_version", "cosine-baseline"),
        metrics_path=getattr(args, "metrics", None),
        source_configs=load_sources(getattr(args, "sources", "config/sources.yaml")),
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
    tau = float(result["tau_gbm"])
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
    # Tuned on GBM probabilities: never write the live cosine threshold, tau_cluster.
    settings["tau_gbm"] = tau
    settings_path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    card_path = Path(args.model_card)
    model_card["tau_gbm"] = tau
    model_card["cluster_level"] = result
    card_path.write_text(json.dumps(model_card, indent=2) + "\n", encoding="utf-8")
    print(
        f"eval cluster: tau_gbm={tau:.6f}; "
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


def run_labeling_active_command(args: argparse.Namespace) -> int:
    from hst.labeling.io import read_jsonl, write_jsonl
    from hst.labeling.select import select_active_pairs
    from hst.schemas import AgreementRelabel, BlockingCandidate, StoryLabel, make_pair_id

    candidates = read_jsonl(args.candidates, BlockingCandidate)
    score_rows = read_jsonl(args.scores)
    scores_by_id = {}
    for row in score_rows:
        pair_id = row.get("pair_id") or make_pair_id(row["a_id"], row["b_id"])
        if pair_id in scores_by_id:
            raise ValueError(f"duplicate active-learning score for pair {pair_id}")
        if "probability" not in row:
            raise ValueError(f"active-learning score for {pair_id} has no probability")
        scores_by_id[pair_id] = row["probability"]
    candidate_ids = {
        make_pair_id(candidate["a_id"], candidate["b_id"])
        for candidate in candidates
    }
    if set(scores_by_id) != candidate_ids:
        raise ValueError(
            "active-learning score IDs must exactly match candidate pair IDs "
            f"(missing={len(candidate_ids - set(scores_by_id))}, "
            f"extra={len(set(scores_by_id) - candidate_ids)})"
        )
    scores = [
        scores_by_id[make_pair_id(candidate["a_id"], candidate["b_id"])]
        for candidate in candidates
    ]
    excluded_pair_ids = set()
    exclude_path = getattr(args, "exclude", None)
    if exclude_path and Path(exclude_path).exists():
        source_path = Path(exclude_path)
        for row in read_jsonl(source_path):
            if isinstance(row.get("pair_id"), str):
                excluded_pair_ids.add(row["pair_id"])
            elif isinstance(row.get("pairs"), str):
                pair_path = Path(row["pairs"])
                if not pair_path.is_absolute():
                    pair_path = source_path.parent / pair_path
                excluded_pair_ids.update(
                    pair["pair_id"] for pair in read_jsonl(pair_path)
                )
            else:
                raise ValueError(
                    f"exclude file row has neither pair_id nor manifest pairs path: {source_path}"
                )
    story_by_headline = {}
    if Path(args.stories).exists():
        for story in read_jsonl(args.stories, StoryLabel):
            for headline_id in story["headline_ids"]:
                story_by_headline[headline_id] = story["story_id"]
    selected = select_active_pairs(
        candidates,
        scores,
        exclude_pair_ids=excluded_pair_ids,
        story_by_headline=story_by_headline,
        uncertainty_count=args.uncertainty,
        random_count=args.random,
        max_per_story=args.max_per_story,
        seed=args.seed,
    )
    write_jsonl(args.output, selected)
    relabels_output = getattr(args, "relabels_output", None)
    if relabels_output:
        write_jsonl(
            relabels_output,
            [
                AgreementRelabel(
                    pair_id=row["pair_id"],
                    a_id=row["a_id"],
                    b_id=row["b_id"],
                    sampling=row["sampling"],
                ).model_dump(mode="json")
                for row in selected
            ],
            AgreementRelabel,
        )
    print(
        f"labeling active: wrote {len(selected)} pairs "
            f"({sum(row['sampling'] == 'random' for row in selected)} uniform random, "
            f"{sum(row['sampling'] == 'uncertain' for row in selected)} uncertain, "
        f"{len(excluded_pair_ids)} previously labeled IDs excluded)"
    )
    return 0


def run_labeling_import_active_command(args: argparse.Namespace) -> int:
    import json
    import re
    from datetime import UTC, date, datetime
    from pathlib import Path

    from hst.labeling.io import read_jsonl, write_jsonl
    from hst.schemas import (
        AgreementRelabel,
        HeadlineRecord,
        PairLabel,
        StoryLabel,
    )

    score_manifest = json.loads(Path(args.score_manifest).read_text(encoding="utf-8"))
    week = str(score_manifest["week"])
    bundle_id = str(score_manifest["bundle_id"])
    week_match = re.fullmatch(r"(\d{4})-W(\d{2})", week)
    if week_match is None:
        raise ValueError(f"invalid ISO week in score manifest: {week}")
    date.fromisocalendar(int(week_match.group(1)), int(week_match.group(2)), 1)
    if not re.fullmatch(r"[A-Za-z0-9._-]+", bundle_id) or bundle_id in {".", ".."}:
        raise ValueError("bundle ID may contain only letters, digits, dot, underscore, and hyphen")
    selected_rows = read_jsonl(args.selected)
    selected_by_id = {}
    for row in selected_rows:
        pair_id = row["pair_id"]
        if pair_id in selected_by_id:
            raise ValueError(f"duplicate selected active pair: {pair_id}")
        if row.get("sampling") not in {"random", "uncertain"}:
            raise ValueError(f"active pair {pair_id} has invalid sampling metadata")
        selected_by_id[pair_id] = row

    snapshot = read_jsonl(args.snapshot, HeadlineRecord)
    snapshot_by_id = {row["id"]: row for row in snapshot}
    stories = read_jsonl(args.stories, StoryLabel)
    story_by_headline = {}
    for story in stories:
        for headline_id in story["headline_ids"]:
            if headline_id in story_by_headline:
                raise ValueError(f"headline {headline_id} appears in multiple weekly stories")
            story_by_headline[headline_id] = story["story_id"]
    for pair_id, selected in selected_by_id.items():
        if (
            selected["a_id"] not in snapshot_by_id
            or selected["b_id"] not in snapshot_by_id
            or selected["a_id"] not in story_by_headline
            or selected["b_id"] not in story_by_headline
        ):
            raise ValueError(f"active pair {pair_id} is missing weekly snapshot/story data")

    relabels = read_jsonl(args.relabels, AgreementRelabel)
    relabel_by_id = {}
    for relabel in relabels:
        pair_id = relabel["pair_id"]
        if pair_id in relabel_by_id:
            raise ValueError(f"duplicate active relabel: {pair_id}")
        if pair_id not in selected_by_id:
            raise ValueError(f"relabel {pair_id} was not in the active selection")
        selected = selected_by_id[pair_id]
        if (relabel["a_id"], relabel["b_id"]) != (
            selected["a_id"],
            selected["b_id"],
        ):
            raise ValueError(f"active relabel endpoints changed for {pair_id}")
        relabel_by_id[pair_id] = relabel

    labeled_at = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
    output = []
    ambiguous_or_unlabeled = 0
    for pair_id, selected in selected_by_id.items():
        relabel = relabel_by_id.get(pair_id)
        if relabel is None or relabel["ambiguous"] or relabel["label"] is None:
            ambiguous_or_unlabeled += 1
            continue
        output.append(PairLabel(
            pair_id=pair_id,
            a_id=selected["a_id"],
            b_id=selected["b_id"],
            label=relabel["label"],
            ambiguous=False,
            label_source="active",
            round=args.round,
            labeled_at=labeled_at,
            sampling=selected["sampling"],
        ).model_dump(mode="json"))
    weekly_dir = Path(args.weekly_dir)
    manifest_path = weekly_dir / "manifest.jsonl"
    manifest_rows = read_jsonl(manifest_path) if manifest_path.exists() else []
    if any(row.get("bundle_id") == bundle_id for row in manifest_rows):
        raise ValueError(f"weekly bundle already exists: {bundle_id}")

    relative_root = Path("runs") / bundle_id
    bundle_dir = weekly_dir / relative_root
    if bundle_dir.exists():
        raise FileExistsError(f"weekly bundle directory already exists: {bundle_dir}")
    relative_paths = {
        "pairs": (relative_root / "labeled_pairs.jsonl").as_posix(),
        "snapshot": (relative_root / "headlines_snapshot.jsonl").as_posix(),
        "stories": (relative_root / "stories.jsonl").as_posix(),
    }
    write_jsonl(bundle_dir / "labeled_pairs.jsonl", output, PairLabel)
    write_jsonl(bundle_dir / "headlines_snapshot.jsonl", snapshot, HeadlineRecord)
    write_jsonl(bundle_dir / "stories.jsonl", stories, StoryLabel)
    manifest_rows.append({
        "bundle_id": bundle_id,
        "week": week,
        "generated_at": score_manifest.get("generated_at"),
        "model_version": score_manifest.get("model_version"),
        "model_hash": score_manifest.get("model_hash"),
        "training_data_hash": score_manifest.get("training_data_hash"),
        **relative_paths,
        "n_selected": len(selected_rows),
        "n_labeled": len(output),
        "n_random": sum(row["sampling"] == "random" for row in output),
        "n_uncertain": sum(row["sampling"] == "uncertain" for row in output),
    })
    write_jsonl(manifest_path, manifest_rows)
    print(
        f"labeling import-active: archived bundle {bundle_id} with {len(output)} labels; "
        f"skipped {ambiguous_or_unlabeled} ambiguous or unlabeled selections"
    )
    return 0


def run_labeling_weak_command(args: argparse.Namespace) -> int:
    from hst.labeling.io import read_jsonl, write_jsonl
    from hst.labeling.weak import weak_positive_pairs
    from hst.schemas import HeadlineRecord, PairLabel

    headlines = read_jsonl(args.snapshot, HeadlineRecord)
    weak_pairs = weak_positive_pairs(headlines)
    write_jsonl(args.output, weak_pairs, PairLabel)
    print(f"labeling weak: wrote {len(weak_pairs)} weak positive pairs")
    return 0


def run_labeling_score_candidates_command(args: argparse.Namespace) -> int:
    import hashlib
    import json
    from datetime import UTC, datetime
    from pathlib import Path
    from tempfile import TemporaryDirectory

    from hst.config import load_settings
    from hst.embed import encode_titles
    from hst.inference import load_gbm_candidate_scorer
    from hst.labeling.io import write_jsonl
    from hst.labeling.score import build_weekly_candidates
    from hst.publish import read_headlines
    from hst.schemas import (
        BlockingCandidate,
        HeadlineRecord,
        StoryLabel,
        make_pair_id,
    )
    from hst.window import headlines_in_window

    settings = load_settings(args.settings)
    latest_by_id = {
        str(row["id"]): row
        for row in read_headlines(args.data_dir)
        if row.get("lang") == "en"
    }
    snapshot = sorted(
        headlines_in_window(list(latest_by_id.values()), settings["window_hours"]),
        key=lambda row: str(row["id"]),
    )
    if not snapshot:
        raise ValueError("the stored headline history contains no current English headlines")
    ids = [str(row["id"]) for row in snapshot]
    titles = [str(row["title_clean"]) for row in snapshot]
    primary_matrix = encode_titles(
        titles,
        args.primary_cache,
        model_name=args.primary_model,
    )
    secondary_matrix = encode_titles(
        titles,
        args.secondary_cache,
        model_name=args.secondary_model,
    )
    if len(primary_matrix) != len(ids) or len(secondary_matrix) != len(ids):
        raise ValueError("embedding counts must match the weekly headline snapshot")
    primary_by_id = dict(zip(ids, primary_matrix, strict=True))
    secondary_by_id = dict(zip(ids, secondary_matrix, strict=True))
    tau = settings.get("tau_cluster")
    if tau is None:
        tau = settings["tau_baseline"]
    candidates, stories = build_weekly_candidates(
        snapshot,
        primary_matrix,
        k=int(settings["blocking_k"]),
        window_hours=int(settings["window_hours"]),
        tau=float(tau),
        method=settings.get("cluster_method", "average"),
    )
    story_state = (
        Path(args.story_state)
        if getattr(args, "story_state", None)
        else Path(args.data_dir) / "state" / "stories_state.json"
    )
    if story_state.exists():
        from hst.tracking import track_clusters

        with TemporaryDirectory(prefix="hst-weekly-story-state-") as temp_dir:
            isolated_state = Path(temp_dir) / "stories_state.json"
            isolated_state.write_bytes(story_state.read_bytes())
            tracked_stories, _ = track_clusters(
                [story["headline_ids"] for story in stories],
                isolated_state,
                first_seen_by_id={
                    str(row["id"]): str(row.get("first_seen_at") or "")
                    for row in snapshot
                },
            )
        stories = [
            {
                "story_id": story["story_id"],
                "headline_ids": sorted(story["members"]),
                "ambiguous": False,
                "roundup": False,
                "reviewed": False,
            }
            for story in tracked_stories
        ]

    model_card_path = Path(args.model_card)
    card = json.loads(model_card_path.read_text(encoding="utf-8"))
    from hst.features import FEATURE_NAMES

    if card.get("feature_list") != FEATURE_NAMES:
        raise ValueError("model card feature list does not match the candidate scorer")
    artifact_hash = hashlib.sha256()
    for artifact in (args.gbm, args.calibrator, args.model_card):
        artifact_hash.update(Path(artifact).read_bytes())
    model_hash = artifact_hash.hexdigest()
    score_candidates = load_gbm_candidate_scorer(
        ids,
        snapshot,
        primary_by_id,
        gbm_path=args.gbm,
        calibrator_path=args.calibrator,
        snapshot_path=args.gold_snapshot,
        pairs_path=args.gold_pairs,
        splits_path=args.splits,
        stories_path=args.gold_stories,
        secondary_embeddings=secondary_by_id,
        primary_model=args.primary_model,
        secondary_model=args.secondary_model,
        primary_cache=args.primary_cache,
        secondary_cache=args.secondary_cache,
    )
    probabilities = score_candidates(candidates)
    if len(probabilities) != len(candidates):
        raise ValueError(
            "candidate scorer did not return one probability for every blocking pair"
        )
    now = datetime.now(UTC)
    generated_at = now.isoformat(timespec="seconds").replace("+00:00", "Z")
    iso_year, iso_week_number, _ = now.isocalendar()
    bundle_id = getattr(args, "bundle_id", None) or (
        "manual-" + now.strftime("%Y%m%dT%H%M%SZ")
    )
    score_rows = [
        {
            "pair_id": make_pair_id(candidate["a_id"], candidate["b_id"]),
            "a_id": candidate["a_id"],
            "b_id": candidate["b_id"],
            "probability": float(probability),
            "model_version": str(card.get("model_version", "unknown")),
            "model_hash": model_hash,
            "scored_at": generated_at,
        }
        for candidate, probability in zip(candidates, probabilities, strict=True)
    ]
    output_paths = (
        Path(args.snapshot_output),
        Path(args.candidates_output),
        Path(args.scores_output),
        Path(args.stories_output),
        Path(args.manifest),
    )
    write_jsonl(output_paths[0], snapshot, HeadlineRecord)
    write_jsonl(output_paths[1], candidates, BlockingCandidate)
    write_jsonl(output_paths[2], score_rows)
    write_jsonl(output_paths[3], stories, StoryLabel)
    output_paths[4].parent.mkdir(parents=True, exist_ok=True)
    output_paths[4].write_text(
        json.dumps({
            "bundle_id": bundle_id,
            "week": f"{iso_year}-W{iso_week_number:02d}",
            "generated_at": generated_at,
            "window_hours": int(settings["window_hours"]),
            "n_headlines": len(snapshot),
            "n_candidates": len(candidates),
            "model_version": card.get("model_version", "unknown"),
            "model_hash": model_hash,
            "training_data_hash": card.get("training_data_hash"),
            "feature_list": FEATURE_NAMES,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"labeling score-candidates: {len(snapshot)} headlines, "
        f"{len(candidates)} candidates scored with {card.get('model_version', 'unknown')}"
    )
    return 0


def run_eval_learning_curve_command(args: argparse.Namespace) -> int:
    from hst.embed import encode_titles
    from hst.eval.learning_curve import learning_curve_experiment
    from hst.eval.run_eval import update_metrics_file
    from hst.features import FEATURE_NAMES, PairFeatureExtractor
    from hst.labeling.io import read_jsonl
    from hst.schemas import (
        BlockingCandidate,
        HeadlineRecord,
        PairLabel,
        StoryLabel,
        make_pair_id,
    )

    pairs = read_jsonl(args.pairs, PairLabel)
    candidates = {}
    for row in read_jsonl(args.candidates, BlockingCandidate):
        pair_id = make_pair_id(row["a_id"], row["b_id"])
        if pair_id in candidates:
            raise ValueError(f"duplicate blocking candidate pair {pair_id}")
        candidates[pair_id] = row
    headlines = {
        row["id"]: row
        for row in read_jsonl(args.snapshot, HeadlineRecord)
    }
    stories = read_jsonl(args.stories, StoryLabel)
    story_by_headline = {
        headline_id: story["story_id"]
        for story in stories
        for headline_id in story["headline_ids"]
    }
    eligible = [
        pair for pair in pairs
        if pair["pair_id"] in candidates
        and not pair["ambiguous"]
        and pair["a_id"] in story_by_headline
        and pair["b_id"] in story_by_headline
        and pair["a_id"] in headlines
        and pair["b_id"] in headlines
    ]
    if len(eligible) < 4:
        raise ValueError("learning curve requires at least four candidate gold pairs")
    labels = [pair["label"] for pair in eligible]
    headline_ids = sorted(headlines)
    primary_matrix = encode_titles(
        [headlines[headline_id]["title_clean"] for headline_id in headline_ids],
        args.embedding_cache,
        model_name=args.primary_model,
    )
    secondary_matrix = encode_titles(
        [headlines[headline_id]["title_clean"] for headline_id in headline_ids],
        args.secondary_embedding_cache,
        model_name=args.secondary_model,
    )
    primary_embeddings = dict(zip(headline_ids, primary_matrix, strict=True))
    secondary_embeddings = dict(zip(headline_ids, secondary_matrix, strict=True))

    def feature_factory(train_indices):
        train_pairs = [eligible[index] for index in train_indices]
        train_headline_ids = {
            headline_id
            for pair in train_pairs
            for headline_id in (pair["a_id"], pair["b_id"])
        }
        extractor = PairFeatureExtractor(
            train_headline_ids,
            headlines,
            train_pairs,
        )
        return extractor.matrix(
            eligible,
            minilm_embeddings=primary_embeddings,
            secondary_embeddings=secondary_embeddings,
        )

    result = learning_curve_experiment(
        None,
        labels,
        eligible,
        story_by_headline,
        feature_factory=feature_factory,
        classifier="lightgbm",
        fractions=(0.10, 0.25, 0.50, 1.00),
        repeats=args.repeats,
        seed=args.seed,
    )
    result["n_pairs"] = len(eligible)
    result["n_stories"] = len({
        story_by_headline[headline_id]
        for pair in eligible
        for headline_id in (pair["a_id"], pair["b_id"])
    })
    result["feature_set"] = FEATURE_NAMES
    result["classifier"] = "lightgbm_fixed_parameters"
    result["status"] = "full_feature_set"
    result["interpretation"] = (
        "The pair feature extractor is refit on each training subset; test stories are "
        "disjoint and cross-partition pairs are excluded."
    )
    result["model_version"] = "phase8-full-feature-curve-v1"
    update_metrics_file(args.metrics, "learning_curve", result)
    print(
        f"eval learning-curve: {len(eligible)} pairs, "
        f"{result['n_stories']} stories, {args.repeats} repeats"
    )
    return 0


def run_eval_drift_command(args: argparse.Namespace) -> int:
    import json
    from pathlib import Path

    from hst.embed import encode_titles
    from hst.eval.drift import enrich_drift_headlines, unsupervised_drift_signals
    from hst.eval.run_eval import update_metrics_file
    from hst.labeling.io import read_jsonl
    from hst.schemas import HeadlineRecord, StoryLabel

    headlines = read_jsonl(args.snapshot, HeadlineRecord)
    stories = read_jsonl(args.stories, StoryLabel)
    story_by_headline = {
        headline_id: story["story_id"]
        for story in stories
        for headline_id in story["headline_ids"]
    }
    embeddings = encode_titles(
        [headline["title_clean"] for headline in headlines],
        args.embedding_cache,
        model_name=args.model,
    )
    enriched = enrich_drift_headlines(headlines, embeddings, story_by_headline)
    training_vocabulary = None
    if getattr(args, "training_vocabulary", None):
        training_vocabulary = set(
            Path(args.training_vocabulary).read_text(encoding="utf-8").split()
        )
    elif Path(args.splits).exists():
        split_payload = json.loads(Path(args.splits).read_text(encoding="utf-8"))
        train_story_ids = set(split_payload["group"]["train_story_ids"])
        training_ids = {
            headline_id
            for headline_id, story_id in story_by_headline.items()
            if story_id in train_story_ids
        }
        training_vocabulary = {
            token.casefold()
            for headline in headlines
            if headline["id"] in training_ids
            for token in headline["title_clean"].split()
        }
    singleton_path = getattr(args, "singleton", None)
    singleton_ids = set()
    if singleton_path:
        singleton_ids = set(json.loads(Path(singleton_path).read_text(encoding="utf-8")))
    for row in enriched:
        if singleton_path:
            row["singleton"] = row["id"] in singleton_ids
    weeks = unsupervised_drift_signals(enriched, training_vocabulary=training_vocabulary)
    for week in weeks.values():
        week["centroid_available"] = week.pop("centroid") is not None

    gold_weeks = _gold_week_drift(
        args,
        headlines,
        stories,
        story_by_headline,
        dict(zip((headline["id"] for headline in headlines), embeddings, strict=True)),
    )
    metrics_path = Path(args.metrics)
    existing_drift = (
        json.loads(metrics_path.read_text(encoding="utf-8")).get("drift") or {}
        if metrics_path.exists()
        else {}
    )
    result = {
        "model_version": "drift-v1",
        "n": len(headlines),
        "n_weeks": len(weeks),
        "weeks": weeks,
        "signal_availability": {
            field: sum(week[field] is not None for week in weeks.values())
            for field in (
                "mean_top_neighbor_cosine",
                "singleton_rate",
                "mean_cluster_size",
                "centroid_available",
                "centroid_cosine_to_previous_week",
                "out_of_vocabulary_rate",
            )
        },
        "gold_weeks": gold_weeks,
        # Written by `eval temporal-drift` from the weekly label bundles; keep it intact.
        "supervised_comparison": existing_drift.get("supervised_comparison") or {
            "status": "not_computed",
            "reason": "run `python -m hst eval temporal-drift` after archiving weekly labels",
        },
    }
    update_metrics_file(args.metrics, "drift", result)
    print(
        f"eval drift: wrote {len(weeks)} weekly drift observations; "
        f"gold-week supervised drift {gold_weeks['status']}"
    )
    return 0


def _gold_week_drift(
    args: argparse.Namespace,
    headlines: list[dict[str, Any]],
    stories: list[dict[str, Any]],
    story_by_headline: dict[str, str],
    primary_embeddings: dict[str, Any],
) -> dict[str, Any]:
    """Spec Phase 8 drift: train on the earliest gold week, score later gold weeks.

    Each gold story belongs to the ISO week of its earliest headline; pairs whose stories fall
    in different weeks are excluded. Frozen, rolling, and expanding training windows reuse the
    leakage-aware weekly experiment, with the untrained cosine baseline on the same pairs.
    """
    from datetime import datetime

    import numpy as np

    from hst.embed import encode_titles
    from hst.eval.drift import iso_week
    from hst.eval.temporal import temporal_drift_experiment
    from hst.features import PairFeatureExtractor
    from hst.labeling.io import read_jsonl
    from hst.schemas import PairLabel

    headline_by_id = {headline["id"]: headline for headline in headlines}

    def timestamp(headline_id: str) -> datetime:
        row = headline_by_id[headline_id]
        value = row.get("published_at") or row["first_seen_at"]
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))

    story_week = {}
    for story in stories:
        members = [hid for hid in story["headline_ids"] if hid in headline_by_id]
        if members:
            story_week[story["story_id"]] = iso_week(min(timestamp(hid) for hid in members))

    pairs: list[dict[str, Any]] = []
    week_by_pair: dict[str, str] = {}
    story_pairs_by_id: dict[str, tuple[str, str]] = {}
    cross_week = 0
    for pair in read_jsonl(args.pairs, PairLabel):
        if pair["ambiguous"]:
            continue
        first = story_by_headline.get(pair["a_id"])
        second = story_by_headline.get(pair["b_id"])
        if first is None or second is None:
            continue
        if story_week.get(first) is None or story_week.get(first) != story_week.get(second):
            cross_week += 1
            continue
        pairs.append(pair)
        week_by_pair[pair["pair_id"]] = story_week[first]
        story_pairs_by_id[pair["pair_id"]] = (first, second)

    headline_ids = sorted(headline_by_id)
    secondary_embeddings = dict(zip(
        headline_ids,
        encode_titles(
            [headline_by_id[hid]["title_clean"] for hid in headline_ids],
            args.secondary_embedding_cache,
            model_name=args.secondary_model,
        ),
        strict=True,
    ))

    def feature_factory(train_indices):
        train_pairs = [pairs[index] for index in train_indices]
        training_ids = {hid for pair in train_pairs for hid in (pair["a_id"], pair["b_id"])}
        extractor = PairFeatureExtractor(training_ids, headline_by_id, train_pairs)
        return extractor.matrix(
            pairs,
            minilm_embeddings=primary_embeddings,
            secondary_embeddings=secondary_embeddings,
        )

    cosine = [
        float(np.dot(primary_embeddings[pair["a_id"]], primary_embeddings[pair["b_id"]]))
        for pair in pairs
    ]
    result = temporal_drift_experiment(
        pairs,
        week_by_pair,
        story_pairs_by_id,
        feature_factory,
        rolling_weeks=args.rolling_weeks,
        n_bootstrap=args.bootstrap,
        seed=1337,
        baseline_scores=cosine,
        baseline_name="cosine",
        evaluation_sampling=None,
    )
    result["model_version"] = "phase8-gold-week-drift-v1"
    result["week_assignment"] = "ISO week of each gold story's earliest headline"
    result["n_pairs"] = len(pairs)
    result["n_cross_week_pairs_excluded"] = cross_week
    result["pairs_by_week"] = {
        week: sum(value == week for value in week_by_pair.values())
        for week in sorted(set(week_by_pair.values()))
    }
    result["classifier"] = "fixed_lightgbm_200_estimators"
    return result


def run_eval_weak_ablation_command(args: argparse.Namespace) -> int:
    import json
    from pathlib import Path

    from hst.embed import encode_titles
    from hst.eval.run_eval import update_metrics_file
    from hst.eval.weak_ablation import weak_label_ablation
    from hst.labeling.io import read_jsonl
    from hst.labeling.weak import weak_positive_pairs
    from hst.schemas import HeadlineRecord, PairLabel, StoryLabel

    pairs = read_jsonl(args.pairs, PairLabel)
    snapshot = read_jsonl(args.snapshot, HeadlineRecord)
    headlines = {row["id"]: row for row in snapshot}
    story_by_headline = {
        headline_id: story["story_id"]
        for story in read_jsonl(args.stories, StoryLabel)
        for headline_id in story["headline_ids"]
    }
    group = json.loads(Path(args.splits).read_text(encoding="utf-8"))["group"]
    pairs_by_id = {pair["pair_id"]: pair for pair in pairs}
    gold_train = [pairs_by_id[pid] for pid in sorted(group["train_pair_ids"])]
    test_pairs = [pairs_by_id[pid] for pid in sorted(group["test_pair_ids"])]
    excluded = {
        headline_id
        for pid in (*group["validation_pair_ids"], *group["test_pair_ids"])
        for headline_id in (pairs_by_id[pid]["a_id"], pairs_by_id[pid]["b_id"])
    }

    variants = {}
    if Path(args.weak_pairs).exists():
        variants["audited_weak_set"] = read_jsonl(args.weak_pairs, PairLabel)
    variants["current_generator"] = weak_positive_pairs(snapshot)

    headline_ids = sorted(headlines)
    titles = [headlines[headline_id]["title_clean"] for headline_id in headline_ids]
    minilm = dict(zip(
        headline_ids,
        encode_titles(titles, args.embedding_cache, model_name=args.primary_model),
        strict=True,
    ))
    secondary = dict(zip(
        headline_ids,
        encode_titles(titles, args.secondary_embedding_cache, model_name=args.secondary_model),
        strict=True,
    ))
    result = weak_label_ablation(
        gold_train,
        test_pairs,
        variants,
        headlines,
        story_by_headline,
        minilm,
        secondary,
        excluded_headline_ids=excluded,
        gold_pair_ids=set(pairs_by_id),
        n_bootstrap=args.bootstrap,
        seed=1337,
    )
    result["model_version"] = "phase8-weak-ablation-v1"
    result["sources"] = {
        "audited_weak_set": str(args.weak_pairs),
        "current_generator": "hst.labeling.weak.weak_positive_pairs over the gold snapshot",
    }
    update_metrics_file(args.metrics, "weak_label_ablation", result)
    def describe(name: str, variant: dict[str, Any]) -> str:
        if variant["status"] != "computed":
            return f"{name}: {variant['n_weak_pairs_used']} pairs used ({variant['reason']})"
        difference = variant["difference_vs_without_weak"]["average_precision_difference"]
        return f"{name}: {variant['n_weak_pairs_used']} pairs used, AP diff {difference:+.4f}"

    summary = ", ".join(describe(name, variant) for name, variant in result["variants"].items())
    print(
        f"eval weak-ablation: without weak AP "
        f"{result['without_weak']['average_precision']:.4f}; {summary}"
    )
    return 0


def run_eval_errors_command(args: argparse.Namespace) -> int:
    import json
    from pathlib import Path

    from hst.eval.run_eval import error_taxonomy, update_metrics_file

    card = json.loads(Path(args.model_card).read_text(encoding="utf-8"))
    result = error_taxonomy(args.errors, model_version=card["model_version"])
    update_metrics_file(args.metrics, "error_taxonomy", result)
    print(f"eval errors: {result['n']} errors, {result['n_unreviewed']} without a cause")
    return 0


def run_eval_live_audit_command(args: argparse.Namespace) -> int:
    import json
    from pathlib import Path

    from hst.embed import encode_titles
    from hst.eval.live_audit import live_audit_report
    from hst.eval.run_eval import update_metrics_file
    from hst.eval.weekly import load_weekly_bundles
    from hst.inference import load_gbm_candidate_scorer

    bundles = load_weekly_bundles(args.manifest)
    card = json.loads(Path(args.model_card).read_text(encoding="utf-8"))
    if card["training_protocol"].get("n_weekly_training_pairs", 0):
        raise ValueError("the audited GBM was trained on weekly labels; use the gold-only model")

    uncertain = [pair for pair in bundles.pairs if pair.get("sampling") == "uncertain"]
    probabilities = None
    if uncertain:
        ids = sorted({pair[end] for pair in uncertain for end in ("a_id", "b_id")})
        records = [bundles.headlines[headline_id] for headline_id in ids]
        vectors = encode_titles([row["title_clean"] for row in records], args.embedding_cache)
        score = load_gbm_candidate_scorer(
            ids,
            records,
            dict(zip(ids, vectors, strict=True)),
            gbm_path=args.gbm,
            calibrator_path=args.calibrator,
            primary_cache=args.embedding_cache,
            secondary_cache=args.secondary_embedding_cache,
        )
        probabilities = dict(zip(
            (pair["pair_id"] for pair in uncertain), score(uncertain), strict=True
        ))
    result = live_audit_report(
        bundles,
        model_version="cosine-baseline",
        calibration_probabilities=probabilities,
        calibration_model_version=card["model_version"],
        n_bootstrap=args.bootstrap,
    )
    update_metrics_file(args.metrics, "live_audit", result)
    print(f"eval live-audit: {result['status']}; {result['n']} random pairs, "
          f"{len(result['weeks'])} weeks")
    return 0


def run_eval_temporal_drift_command(args: argparse.Namespace) -> int:
    import json
    from pathlib import Path

    import numpy as np

    from hst.embed import encode_titles
    from hst.eval.run_eval import update_metrics_file
    from hst.eval.temporal import temporal_drift_experiment
    from hst.eval.weekly import load_weekly_bundles
    from hst.features import FEATURE_NAMES, PairFeatureExtractor

    bundles = load_weekly_bundles(args.manifest)
    manifest_rows = bundles.manifest_rows
    pairs = bundles.pairs
    headlines = bundles.headlines
    week_by_pair = bundles.week_by_pair
    story_pairs_by_id = bundles.story_pairs_by_id

    embedding_maps = None

    def load_embedding_maps():
        nonlocal embedding_maps
        if embedding_maps is None:
            headline_ids = sorted(headlines)
            primary_matrix = encode_titles(
                [headlines[headline_id]["title_clean"] for headline_id in headline_ids],
                args.embedding_cache,
                model_name=args.primary_model,
            )
            secondary_matrix = encode_titles(
                [headlines[headline_id]["title_clean"] for headline_id in headline_ids],
                args.secondary_embedding_cache,
                model_name=args.secondary_model,
            )
            embedding_maps = (
                dict(zip(headline_ids, primary_matrix, strict=True)),
                dict(zip(headline_ids, secondary_matrix, strict=True)),
            )
        return embedding_maps

    def feature_factory(train_indices):
        primary_embeddings, secondary_embeddings = load_embedding_maps()
        train_pairs = [pairs[index] for index in train_indices]
        training_ids = {
            headline_id
            for pair in train_pairs
            for headline_id in (pair["a_id"], pair["b_id"])
        }
        extractor = PairFeatureExtractor(training_ids, headlines, train_pairs)
        return extractor.matrix(
            pairs,
            minilm_embeddings=primary_embeddings,
            secondary_embeddings=secondary_embeddings,
        )

    # The live baseline scores pairs by MiniLM cosine on L2-normalized embeddings; PR-AUC
    # depends only on the ranking, so raw cosine is the baseline score.
    cosine_scores = None
    if pairs:
        primary_embeddings, _ = load_embedding_maps()
        cosine_scores = [
            float(np.dot(primary_embeddings[pair["a_id"]], primary_embeddings[pair["b_id"]]))
            for pair in pairs
        ]

    result = temporal_drift_experiment(
        pairs,
        week_by_pair,
        story_pairs_by_id,
        feature_factory,
        rolling_weeks=args.rolling_weeks,
        n_bootstrap=args.bootstrap,
        seed=args.seed,
        baseline_scores=cosine_scores,
        baseline_name="cosine",
    )
    result["n_pairs"] = len(pairs)
    result["n_random_audit_pairs"] = sum(
        pair["sampling"] == "random" and not pair["ambiguous"]
        for pair in pairs
    )
    result["n_random_audit_weeks"] = len({
        week_by_pair[str(pair["pair_id"])]
        for pair in pairs
        if pair["sampling"] == "random" and not pair["ambiguous"]
    })
    result["n_bundles"] = len(manifest_rows)
    result["n_bundle_weeks"] = len({str(row["week"]) for row in manifest_rows})
    result["feature_set"] = FEATURE_NAMES
    result["classifier"] = "fixed_lightgbm_200_estimators"
    result["model_version"] = "phase8-temporal-drift-v1"

    metrics_path = Path(args.metrics)
    if metrics_path.exists():
        existing_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    else:
        existing_metrics = {}
    drift_report = existing_metrics.get("drift") or {}
    drift_report["supervised_comparison"] = result
    update_metrics_file(args.metrics, "drift", drift_report)
    print(
        f"eval temporal-drift: {result['status']}; "
        f"{result['n_random_audit_pairs']} random audit pairs across {result['n_weeks']} weeks"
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
    from hst.eval.metrics import raw_ranking_report
    from hst.eval.pair import (
        feature_ablation_report,
        fit_and_evaluate_split,
        latest_week_evaluation,
        make_temporal_train_validation,
        metric_report,
        validate_pair_partitions,
    )
    from hst.eval.run_eval import export_pair_errors, update_metrics_file
    from hst.eval.weekly import (
        load_weekly_bundles,
        split_weekly_for_candidate,
        weekly_story_map,
    )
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

    split_payload = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    group = split_payload["group"]
    weekly_split = None
    if getattr(args, "weekly_manifest", None) and Path(args.weekly_manifest).exists():
        bundles = load_weekly_bundles(args.weekly_manifest)
        gold_by_id = {pair["pair_id"]: pair for pair in pairs}
        held_out_headlines = {
            headline_id
            for pair_id in (*group["validation_pair_ids"], *group["test_pair_ids"])
            if pair_id in gold_by_id
            for headline_id in (gold_by_id[pair_id]["a_id"], gold_by_id[pair_id]["b_id"])
        }
        weekly_split = split_weekly_for_candidate(
            bundles,
            excluded_headline_ids=held_out_headlines,
        )
        for headline_id, row in bundles.headlines.items():
            headlines.setdefault(headline_id, row)
        for headline_id, story_id in weekly_story_map(bundles).items():
            story_by_headline.setdefault(headline_id, story_id)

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
    if weekly_split is not None:
        # Weekly labels are training-only: they never enter validation or the fixed test split.
        train_pairs = train_pairs + weekly_split["training_pairs"]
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
    if weekly_split is not None:
        result["weekly_labels"] = {
            "manifest": str(args.weekly_manifest),
            "training_weeks": weekly_split["training_weeks"],
            "n_training_pairs": len(weekly_split["training_pairs"]),
            "n_gold_training_pairs": len(train_pairs) - len(weekly_split["training_pairs"]),
            "dropped_for_gold_overlap": weekly_split["dropped_for_gold_overlap"],
            "held_out_week": weekly_split["latest_week"],
            "latest_week_evaluation": latest_week_evaluation(
                group_bundle,
                weekly_split["audit_pairs"],
                story_by_headline,
                minilm_embeddings,
                secondary_embeddings,
                week=weekly_split["latest_week"],
                n_bootstrap=args.bootstrap,
            ),
        }

    for split, bundle in ((group_test, group_bundle), (temporal_test, temporal_bundle)):
        split["raw_ranking"] = raw_ranking_report(
            bundle["evaluation_y"],
            {"lightgbm_calibrated": bundle["evaluation_scores_raw_gbm"]},
            bundle["evaluation_scores"]["tuned_cosine_baseline"],
            bundle["evaluation_groups"],
            n_bootstrap=args.bootstrap,
            seed=1337,
        )

    def calibration_report(bundle: dict[str, Any]) -> dict[str, Any]:
        """Calibrated reliability bins, with the raw GBM's bins under ``uncalibrated``."""
        labels = bundle["evaluation_y"]
        return reliability_diagram(
            labels, bundle["evaluation_scores"]["lightgbm_calibrated"]
        ) | {
            "uncalibrated": reliability_diagram(labels, bundle["evaluation_scores_raw_gbm"]),
        }

    update_metrics_file(args.metrics, "pair_level", result)
    update_metrics_file(args.metrics, "ablations", {
        "model_version": "phase4-gbm-v1",
        "group_test": ablations,
    })
    update_metrics_file(args.metrics, "calibration", {
        "model_version": "phase4-gbm-v1",
        "group_test": calibration_report(group_bundle),
        "temporal_holdout": calibration_report(temporal_bundle),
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
            "weekly_training_weeks": (
                weekly_split["training_weeks"] if weekly_split is not None else []
            ),
            "n_weekly_training_pairs": (
                len(weekly_split["training_pairs"]) if weekly_split is not None else 0
            ),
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


def run_phase6_benchmark_command(args: argparse.Namespace) -> int:
    import json
    import os
    import platform
    import sys
    from pathlib import Path

    import torch

    from hst.eval.phase6_benchmark import benchmark_phase6_cross_encoder
    from hst.labeling.io import read_jsonl
    from hst.schemas import BlockingCandidate, HeadlineRecord, PairLabel, StoryLabel

    pairs = read_jsonl(args.pairs, PairLabel)
    candidates = read_jsonl(args.candidates, BlockingCandidate)
    snapshot = read_jsonl(args.snapshot, HeadlineRecord)
    stories = read_jsonl(args.stories, StoryLabel)
    story_by_headline = {}
    for story in stories:
        for headline_id in story["headline_ids"]:
            if headline_id in story_by_headline:
                raise ValueError(f"headline {headline_id} appears in multiple story labels")
            story_by_headline[headline_id] = story["story_id"]
    model_card = json.loads(Path(args.cross_encoder_model_card).read_text(encoding="utf-8"))
    split_payload = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    report = benchmark_phase6_cross_encoder(
        pairs,
        candidates,
        {headline["id"]: headline for headline in snapshot},
        story_by_headline,
        split_payload,
        args.model,
        args.output,
        latency_pairs=args.latency_pairs,
        batch_size=args.batch_size,
        latency_repeats=args.latency_repeats,
        max_length=(
            args.max_length
            if args.max_length is not None
            else model_card["training_protocol"].get("max_length", 128)
        ),
        n_bootstrap=args.bootstrap,
        seed=1337,
    )
    report["selected_seed"] = model_card["selected_seed"]
    report["model_version"] = model_card["model_version"]
    report["environment"] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "torch": torch.__version__,
    }
    benchmark_path = Path(args.output) / "phase6_inference_benchmark.json"
    benchmark_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    model_card["training_protocol"]["score_output_transform"] = "sigmoid_single_logit"
    model_card["phase6_inference_benchmark_path"] = str(benchmark_path)
    Path(args.cross_encoder_model_card).write_text(
        json.dumps(model_card, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "phase6 benchmark: "
        f"FP32={report['latency_per_5000_candidates']['fp32']['median_seconds']:.2f}s; "
        f"INT8={report['latency_per_5000_candidates']['dynamic_int8']['median_seconds']:.2f}s "
        "per 5,000 candidates; "
        f"test AP delta={report['quality']['average_precision_difference_int8_minus_fp32']:+.4f}"
    )
    return 0


def run_eval_stack_command(args: argparse.Namespace) -> int:
    import json
    from collections import defaultdict
    from hashlib import sha256
    from pathlib import Path

    from hst.embed import encode_titles
    from hst.eval.pair import _cosine_scores, validate_pair_partitions
    from hst.eval.phase6 import (
        evaluate_phase6_clusters,
        fit_and_evaluate_phase6_stack,
    )
    from hst.eval.run_eval import update_metrics_file
    from hst.features import FEATURE_NAMES, PairFeatureExtractor
    from hst.labeling.io import read_jsonl
    from hst.models.calibrate import reliability_diagram
    from hst.models.cross_encoder import build_stacked_features
    from hst.schemas import (
        AgreementRelabel,
        BlockingCandidate,
        HeadlineRecord,
        PairLabel,
        StoryLabel,
        make_pair_id,
    )

    pairs = read_jsonl(args.pairs, PairLabel)
    headlines = {
        row["id"]: row
        for row in read_jsonl(args.snapshot, HeadlineRecord)
    }
    stories = read_jsonl(args.stories, StoryLabel)
    story_by_headline = {}
    for story in stories:
        for headline_id in story["headline_ids"]:
            if headline_id in story_by_headline:
                raise ValueError(f"headline {headline_id} appears in multiple story labels")
            story_by_headline[headline_id] = story["story_id"]

    split_path = Path(args.splits)
    split_file_hash = sha256(split_path.read_bytes()).hexdigest()
    split_payload = json.loads(split_path.read_text(encoding="utf-8"))
    model_card_path = Path(args.model_card)
    phase4_card = json.loads(model_card_path.read_text(encoding="utf-8"))
    cross_encoder_card = json.loads(
        Path(args.cross_encoder_model_card).read_text(encoding="utf-8")
    )
    if phase4_card.get("split_file_hash") != split_file_hash:
        raise ValueError("Phase 4 model card was trained with a different fixed split")
    if phase4_card.get("training_data_hash") != cross_encoder_card.get("training_data_hash"):
        raise ValueError("Phase 4 and cross-encoder model cards reference different training data")
    pairs_by_id = {pair["pair_id"]: pair for pair in pairs}
    if len(pairs_by_id) != len(pairs):
        raise ValueError("gold pair file contains duplicate pair IDs")
    validate_pair_partitions(pairs_by_id, split_payload, story_by_headline)
    group = split_payload["group"]
    expected_final_source = f"seed_{cross_encoder_card['selected_seed']}"

    def select_pairs(pair_ids: list[str]) -> list[dict[str, Any]]:
        missing = set(pair_ids) - set(pairs_by_id)
        if missing:
            raise ValueError(f"fixed split references missing pair IDs: {sorted(missing)[:5]}")
        return [pairs_by_id[pair_id] for pair_id in pair_ids]

    train_pairs = select_pairs(group["train_pair_ids"])
    validation_pairs = select_pairs(group["validation_pair_ids"])
    test_pairs = select_pairs(group["test_pair_ids"])
    cross_encoder_protocol = cross_encoder_card["training_protocol"]
    if (
        cross_encoder_protocol["grouped_oof_train_pairs_scored"] != len(train_pairs)
        or cross_encoder_protocol["grouped_oof_train_pair_coverage"] != 1.0
    ):
        raise ValueError("cross-encoder model card does not confirm complete grouped OOF coverage")

    score_rows_by_partition: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    with Path(args.cross_encoder_scores).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            partition = row["partition"]
            pair_id = row["pair_id"]
            if pair_id in score_rows_by_partition[partition]:
                raise ValueError(
                    f"duplicate cross-encoder score for {partition} pair {pair_id}"
                )
            score_rows_by_partition[partition][pair_id] = row

    def scores_for(
        partition: str,
        partition_pairs: list[dict[str, Any]],
        expected_source: str | None = None,
    ) -> list[float]:
        rows = score_rows_by_partition[partition]
        expected_ids = {pair["pair_id"] for pair in partition_pairs}
        if set(rows) != expected_ids:
            missing = expected_ids - set(rows)
            extra = set(rows) - expected_ids
            raise ValueError(
                f"{partition} cross-encoder score IDs differ from fixed split "
                f"(missing={len(missing)}, extra={len(extra)})"
            )
        if expected_source and any(
            row["score_source"] != expected_source for row in rows.values()
        ):
            raise ValueError(f"{partition} scores must come from {expected_source}")
        return [float(rows[pair["pair_id"]]["cross_encoder_score"]) for pair in partition_pairs]

    train_cross_scores = scores_for("train", train_pairs, "grouped_oof")
    validation_cross_scores = scores_for(
        "validation",
        validation_pairs,
        expected_final_source,
    )
    test_cross_scores = scores_for(
        "group_test",
        test_pairs,
        expected_final_source,
    )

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
        raise ValueError("embedding count must match headline snapshot")
    primary_embeddings = dict(zip(headline_ids, primary_matrix, strict=True))
    secondary_embeddings = dict(zip(headline_ids, secondary_matrix, strict=True))

    train_headline_ids = {
        pair[endpoint]
        for pair in train_pairs
        for endpoint in ("a_id", "b_id")
    }
    extractor = PairFeatureExtractor(
        train_headline_ids,
        headlines,
        train_pairs,
    )
    train_features = extractor.matrix(
        train_pairs,
        minilm_embeddings=primary_embeddings,
        secondary_embeddings=secondary_embeddings,
    )
    validation_features = extractor.matrix(
        validation_pairs,
        minilm_embeddings=primary_embeddings,
        secondary_embeddings=secondary_embeddings,
    )
    test_features = extractor.matrix(
        test_pairs,
        minilm_embeddings=primary_embeddings,
        secondary_embeddings=secondary_embeddings,
    )

    if phase4_card.get("feature_list") != FEATURE_NAMES:
        raise ValueError("Phase 4 model-card feature list does not match the extractor")
    parameters = dict(phase4_card["training_protocol"]["selected_parameters"])
    parameters["n_jobs"] = 1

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
    clean_indices = [
        index
        for index, pair in enumerate(test_pairs)
        if not pair["ambiguous"] and pair["pair_id"] not in disagreement_ids
    ]

    bundle = fit_and_evaluate_phase6_stack(
        train_features,
        validation_features,
        test_features,
        train_cross_scores,
        validation_cross_scores,
        test_cross_scores,
        train_pairs,
        validation_pairs,
        test_pairs,
        story_by_headline,
        parameters,
        clean_test_indices=clean_indices,
        test_cosine_scores=_cosine_scores(test_pairs, primary_embeddings),
        n_bootstrap=args.bootstrap,
        seed=1337,
    )
    report = bundle["report"]
    report["clean_subset"]["excluded_ambiguous"] = sum(
        pair["ambiguous"] for pair in test_pairs
    )
    report["clean_subset"]["excluded_owner_disagreements"] = sum(
        pair["pair_id"] in disagreement_ids for pair in test_pairs
    )
    report["training_protocol"] = {
        "feature_list": [*FEATURE_NAMES, "cross_encoder_score"],
        "base_lightgbm_parameters": parameters,
        "cross_encoder_training_data_hash": cross_encoder_card["training_data_hash"],
        "cross_encoder_scores_hash": sha256(
            Path(args.cross_encoder_scores).read_bytes()
        ).hexdigest(),
        "candidate_scores_hash": sha256(
            Path(args.candidate_scores).read_bytes()
        ).hexdigest(),
        "split_file_hash": split_file_hash,
    }
    validation_labels = [pair["label"] for pair in validation_pairs]
    validation_scores = bundle["validation_scores"]
    test_labels = [pair["label"] for pair in test_pairs]
    test_scores = bundle["test_scores"]
    report["calibration"]["reliability"] = {
        method: {
            "validation": reliability_diagram(
                validation_labels,
                validation_scores[method],
            ),
            "group_test": reliability_diagram(test_labels, test_scores[method]),
        }
        for method in validation_scores
    }

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates = read_jsonl(args.candidates, BlockingCandidate)
    snapshot_ids = set(headlines)

    def candidates_for_story_ids(story_ids: set[str]) -> list[dict[str, Any]]:
        return [
            pair for pair in candidates
            if pair["a_id"] in snapshot_ids
            and pair["b_id"] in snapshot_ids
            and story_by_headline[pair["a_id"]] in story_ids
            and story_by_headline[pair["b_id"]] in story_ids
        ]

    validation_candidates = candidates_for_story_ids(set(group["validation_story_ids"]))
    test_candidates = candidates_for_story_ids(set(group["test_story_ids"]))
    candidate_score_rows: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    with Path(args.candidate_scores).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            partition = row["partition"]
            pair_id = row["pair_id"]
            if pair_id in candidate_score_rows[partition]:
                raise ValueError(f"duplicate {partition} candidate score for {pair_id}")
            candidate_score_rows[partition][pair_id] = row

    def candidate_cross_scores(
        partition: str,
        partition_candidates: list[dict[str, Any]],
    ) -> list[float]:
        rows = candidate_score_rows[partition]
        expected_ids = {
            make_pair_id(pair["a_id"], pair["b_id"])
            for pair in partition_candidates
        }
        if set(rows) != expected_ids:
            raise ValueError(
                f"{partition} candidate score IDs differ from blocking split "
                f"(missing={len(expected_ids - set(rows))}, "
                f"extra={len(set(rows) - expected_ids)})"
            )
        return [
            float(rows[make_pair_id(pair["a_id"], pair["b_id"])]["cross_encoder_score_fp32"])
            for pair in partition_candidates
        ]

    validation_candidate_ce = candidate_cross_scores("validation", validation_candidates)
    test_candidate_ce = candidate_cross_scores("group_test", test_candidates)
    validation_candidate_features = extractor.matrix(
        validation_candidates,
        minilm_embeddings=primary_embeddings,
        secondary_embeddings=secondary_embeddings,
    )
    test_candidate_features = extractor.matrix(
        test_candidates,
        minilm_embeddings=primary_embeddings,
        secondary_embeddings=secondary_embeddings,
    )
    validation_candidate_scores = {
        "cross_encoder_alone": bundle["cross_encoder_calibrator"].predict(
            validation_candidate_ce
        ).tolist(),
        "lightgbm_alone": bundle["base_calibrator"].predict(
            bundle["base_model"].predict_proba(validation_candidate_features)
        ).tolist(),
        "lightgbm_stacked": bundle["stacked_calibrator"].predict(
            bundle["stacked_model"].predict_proba(
                build_stacked_features(
                    validation_candidate_features,
                    validation_candidate_ce,
                )
            )
        ).tolist(),
    }
    test_candidate_scores = {
        "cross_encoder_alone": bundle["cross_encoder_calibrator"].predict(
            test_candidate_ce
        ).tolist(),
        "lightgbm_alone": bundle["base_calibrator"].predict(
            bundle["base_model"].predict_proba(test_candidate_features)
        ).tolist(),
        "lightgbm_stacked": bundle["stacked_calibrator"].predict(
            bundle["stacked_model"].predict_proba(
                build_stacked_features(test_candidate_features, test_candidate_ce)
            )
        ).tolist(),
    }
    validation_headline_ids = [
        headline_id for headline_id in headline_ids
        if story_by_headline[headline_id] in set(group["validation_story_ids"])
    ]
    test_headline_ids = [
        headline_id for headline_id in headline_ids
        if story_by_headline[headline_id] in set(group["test_story_ids"])
    ]
    excluded_test_story_ids = {
        story_by_headline[pair[endpoint]]
        for pair in test_pairs
        if pair["ambiguous"] or pair["pair_id"] in disagreement_ids
        for endpoint in ("a_id", "b_id")
    }
    clean_test_headline_ids = [
        headline_id for headline_id in test_headline_ids
        if story_by_headline[headline_id] not in excluded_test_story_ids
    ]
    report["cluster_evaluation"] = evaluate_phase6_clusters(
        validation_headline_ids,
        [story_by_headline[item] for item in validation_headline_ids],
        validation_candidates,
        validation_candidate_scores,
        test_headline_ids,
        [story_by_headline[item] for item in test_headline_ids],
        test_candidates,
        test_candidate_scores,
        clean_test_headline_ids,
        n_bootstrap=args.bootstrap,
        seed=1337,
    )
    report["inference_benchmark"] = json.loads(
        Path(args.inference_benchmark).read_text(encoding="utf-8")
    )

    bundle["base_model"].save(output_dir / "lightgbm_alone.txt")
    bundle["stacked_model"].save(output_dir / "lightgbm_stacked.txt")
    bundle["stacked_calibrator"].save(output_dir / "stacked_calibrator.json")
    bundle["base_calibrator"].save(output_dir / "lightgbm_calibrator.json")
    bundle["cross_encoder_calibrator"].save(output_dir / "cross_encoder_calibrator.json")

    score_output = output_dir / "group_test_scores.jsonl"
    with score_output.open("w", encoding="utf-8") as stream:
        for index, pair in enumerate(test_pairs):
            stream.write(json.dumps({
                "pair_id": pair["pair_id"],
                "label": pair["label"],
                **{
                    f"{method}_probability": float(scores[index])
                    for method, scores in test_scores.items()
                },
            }) + "\n")

    metrics_path = Path(args.metrics)
    update_metrics_file(metrics_path, "cross_encoder_level", report)
    phase4_card["phase6_stacking"] = {
        **report,
        "lightgbm_model_path": str(output_dir / "lightgbm_alone.txt"),
        "stacked_model_path": str(output_dir / "lightgbm_stacked.txt"),
        "lightgbm_calibrator_path": str(output_dir / "lightgbm_calibrator.json"),
        "cross_encoder_calibrator_path": str(output_dir / "cross_encoder_calibrator.json"),
        "stacked_calibrator_path": str(output_dir / "stacked_calibrator.json"),
        "candidate_scores_path": str(args.candidate_scores),
        "cross_encoder_scores_path": str(args.cross_encoder_scores),
        "group_test_scores_path": str(score_output),
    }
    model_card_path.write_text(
        json.dumps(phase4_card, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "eval stack: "
        f"CE AP={report['group_test']['cross_encoder_alone']['average_precision']:.4f}; "
        f"LightGBM AP={report['group_test']['lightgbm_alone']['average_precision']:.4f}; "
        f"stack AP={report['group_test']['lightgbm_stacked']['average_precision']:.4f}"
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


def run_cross_encoder_command(args: argparse.Namespace) -> int:
    import json

    from hst.labeling.io import read_jsonl
    from hst.models.cross_encoder import CrossEncoderInference, measure_inference_latency
    from hst.schemas import HeadlineRecord, PairLabel

    pairs = read_jsonl(args.pairs, PairLabel)
    snapshot = read_jsonl(args.snapshot, HeadlineRecord)
    headlines = {headline["id"]: headline for headline in snapshot}
    inferencer = CrossEncoderInference(
        args.model,
        cache_dir=args.cache,
        quantized=args.quantized,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )
    scores = inferencer.predict(pairs, headlines)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(
            json.dumps({
                "pair_id": pair["pair_id"],
                "cross_encoder_score": float(score),
                "quantized_int8": args.quantized,
            }) + "\n"
            for pair, score in zip(pairs, scores, strict=True)
        ),
        encoding="utf-8",
    )
    if args.latency_pairs:
        latency_texts = [
            [pair["title_clean"], pair["title_clean"]]
            for pair in snapshot[: args.latency_pairs]
        ]
        args_latency = measure_inference_latency(
            latency_texts,
            batch_size=args.batch_size,
            repeats=args.latency_repeats,
            model_name_or_path=args.model,
            quantized=args.quantized,
            max_length=args.max_length,
        )
        print(
            "cross-encoder latency: "
            f"{args_latency['median_seconds']:.6f}s for "
            f"{args_latency['n_pairs']} pairs "
            f"(median {args_latency['median_ms_per_pair']:.3f} ms/pair)"
        )
    print(f"cross-encoder: wrote {len(scores)} scores to {args.output}")
    return 0


def run_train_cross_encoder_command(args: argparse.Namespace) -> int:
    import json

    from hst.labeling.io import read_jsonl
    from hst.models.cross_encoder_train import train_cross_encoder
    from hst.schemas import HeadlineRecord, PairLabel, StoryLabel

    pairs = read_jsonl(args.pairs, PairLabel)
    snapshot = read_jsonl(args.snapshot, HeadlineRecord)
    stories = read_jsonl(args.stories, StoryLabel)
    story_by_headline = {}
    for story in stories:
        for headline_id in story["headline_ids"]:
            if headline_id in story_by_headline:
                raise ValueError(f"headline {headline_id} appears in multiple story labels")
            story_by_headline[headline_id] = story["story_id"]
    split_payload = json.loads(Path(args.splits).read_text(encoding="utf-8"))
    result = train_cross_encoder(
        pairs,
        {headline["id"]: headline for headline in snapshot},
        story_by_headline,
        split_payload,
        output_dir=args.output,
        model_name=args.model,
        seeds=args.seeds,
        n_folds=args.folds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        patience=args.patience,
        max_length=args.max_length,
        device=args.device,
        reuse_final_model=args.reuse_final_model,
    )
    print(
        f"cross-encoder training: selected seed {result['selected_seed']}; "
        f"group-test AP={result['metrics']['group_test_average_precision']:.4f}; "
        f"temporal AP={result['metrics']['temporal_test_average_precision']:.4f}; "
        f"OOF coverage={result['training_protocol']['grouped_oof_train_pair_coverage']:.1%}"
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
    cluster_parser.add_argument("--gbm", default="models/gbm.txt")
    cluster_parser.add_argument("--calibrator", default="models/calibrator.json")
    cluster_parser.add_argument("--model-card", default="models/model_card.json")
    cluster_parser.add_argument("--snapshot", default="eval/gold/headlines_snapshot.jsonl")
    cluster_parser.add_argument("--pairs", default="eval/gold/pairs.jsonl")
    cluster_parser.add_argument("--splits", default="eval/gold/splits.json")
    cluster_parser.add_argument("--stories", default="eval/gold/stories.jsonl")
    cluster_parser.add_argument("--cache", default="~/.cache/hst/phase4-primary.json")
    cluster_parser.add_argument("--secondary-cache", default="~/.cache/hst/phase4-secondary.json")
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
    publish_parser.add_argument("--metrics", default="eval/gold/metrics.json")
    publish_parser.add_argument("--sources", default="config/sources.yaml")
    publish_parser.set_defaults(handler=run_publish_command)
    cross_encoder_parser = subparsers.add_parser("cross-encoder")
    cross_encoder_parser.add_argument("--pairs", default="eval/gold/pairs.jsonl")
    cross_encoder_parser.add_argument(
        "--snapshot",
        default="eval/gold/headlines_snapshot.jsonl",
    )
    cross_encoder_parser.add_argument(
        "--model",
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
    )
    cross_encoder_parser.add_argument(
        "--cache",
        default="~/.cache/huggingface",
    )
    cross_encoder_parser.add_argument(
        "--output",
        default="eval/gold/cross_encoder_scores.jsonl",
    )
    cross_encoder_parser.add_argument("--batch-size", type=int, default=32)
    cross_encoder_parser.add_argument("--max-length", type=int, default=128)
    cross_encoder_parser.add_argument("--quantized", action="store_true")
    cross_encoder_parser.add_argument("--latency-pairs", type=int, default=0)
    cross_encoder_parser.add_argument("--latency-repeats", type=int, default=3)
    cross_encoder_parser.set_defaults(handler=run_cross_encoder_command)
    phase6_benchmark_parser = subparsers.add_parser("phase6-benchmark")
    phase6_benchmark_parser.add_argument("--pairs", default="eval/gold/pairs.jsonl")
    phase6_benchmark_parser.add_argument(
        "--candidates",
        default="eval/gold/blocking_candidates.jsonl",
    )
    phase6_benchmark_parser.add_argument("--snapshot", default="eval/gold/headlines_snapshot.jsonl")
    phase6_benchmark_parser.add_argument("--stories", default="eval/gold/stories.jsonl")
    phase6_benchmark_parser.add_argument("--splits", default="eval/gold/splits.json")
    phase6_benchmark_parser.add_argument(
        "--cross-encoder-model-card",
        default="scratch/cross_encoder_oof_complete/model_card.json",
    )
    phase6_benchmark_parser.add_argument(
        "--model",
        default="scratch/cross_encoder_oof_complete/final_model",
    )
    phase6_benchmark_parser.add_argument(
        "--output",
        default="scratch/cross_encoder_oof_complete/stack",
    )
    phase6_benchmark_parser.add_argument("--latency-pairs", type=int, default=5000)
    phase6_benchmark_parser.add_argument("--batch-size", type=int, default=32)
    phase6_benchmark_parser.add_argument("--max-length", type=int)
    phase6_benchmark_parser.add_argument("--latency-repeats", type=int, default=3)
    phase6_benchmark_parser.add_argument("--bootstrap", type=int, default=1000)
    phase6_benchmark_parser.set_defaults(handler=run_phase6_benchmark_command)
    train_cross_encoder_parser = subparsers.add_parser("train-cross-encoder")
    train_cross_encoder_parser.add_argument("--pairs", default="eval/gold/pairs.jsonl")
    train_cross_encoder_parser.add_argument(
        "--snapshot",
        default="eval/gold/headlines_snapshot.jsonl",
    )
    train_cross_encoder_parser.add_argument("--stories", default="eval/gold/stories.jsonl")
    train_cross_encoder_parser.add_argument("--splits", default="eval/gold/splits.json")
    train_cross_encoder_parser.add_argument("--output", default="scratch/cross_encoder")
    train_cross_encoder_parser.add_argument(
        "--model",
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
    )
    train_cross_encoder_parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[1337, 1338, 1339],
    )
    train_cross_encoder_parser.add_argument("--folds", type=int, default=5)
    train_cross_encoder_parser.add_argument("--epochs", type=int, default=3)
    train_cross_encoder_parser.add_argument("--batch-size", type=int, default=16)
    train_cross_encoder_parser.add_argument("--learning-rate", type=float, default=2e-5)
    train_cross_encoder_parser.add_argument("--patience", type=int, default=1)
    train_cross_encoder_parser.add_argument("--max-length", type=int, default=128)
    train_cross_encoder_parser.add_argument(
        "--reuse-final-model",
        action="store_true",
        help="regenerate OOF scores without retraining or replacing final model weights",
    )
    train_cross_encoder_parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    train_cross_encoder_parser.set_defaults(handler=run_train_cross_encoder_command)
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
    active_parser = labeling_subparsers.add_parser("active")
    active_parser.add_argument("--candidates", default="eval/gold/blocking_candidates.jsonl")
    active_parser.add_argument(
        "--scores",
        required=True,
        help="JSONL with pair_id and calibrated model probability for every candidate",
    )
    active_parser.add_argument("--stories", default="eval/gold/stories.jsonl")
    active_parser.add_argument("--output", default="eval/gold/active_pairs.jsonl")
    active_parser.add_argument(
        "--relabels-output",
        help="optional clean AgreementRelabel template retaining random/uncertain provenance",
    )
    active_parser.add_argument(
        "--exclude",
        default="eval/weekly/manifest.jsonl",
        help="previously labeled pair JSONL; existing pair IDs are not selected again",
    )
    active_parser.add_argument("--uncertainty", type=int, default=50)
    active_parser.add_argument("--random", type=int, default=20)
    active_parser.add_argument("--max-per-story", type=int, default=3)
    active_parser.add_argument("--seed", type=int, default=1337)
    active_parser.set_defaults(handler=run_labeling_active_command)
    import_active_parser = labeling_subparsers.add_parser("import-active")
    import_active_parser.add_argument("--selected", required=True)
    import_active_parser.add_argument("--relabels", required=True)
    import_active_parser.add_argument("--snapshot", required=True)
    import_active_parser.add_argument("--stories", required=True)
    import_active_parser.add_argument("--score-manifest", required=True)
    import_active_parser.add_argument("--weekly-dir", default="eval/weekly")
    import_active_parser.add_argument("--round", type=int, default=1)
    import_active_parser.set_defaults(handler=run_labeling_import_active_command)
    score_candidates_parser = labeling_subparsers.add_parser("score-candidates")
    score_candidates_parser.add_argument("--data-dir", default="data")
    score_candidates_parser.add_argument(
        "--bundle-id",
        help="stable weekly run ID; defaults to a timestamp for manual runs",
    )
    score_candidates_parser.add_argument(
        "--story-state",
        help="optional prior tracker state; defaults to <data-dir>/state/stories_state.json",
    )
    score_candidates_parser.add_argument("--settings", default="config/settings.yaml")
    score_candidates_parser.add_argument(
        "--snapshot-output",
        default="scratch/weekly/headlines.jsonl",
    )
    score_candidates_parser.add_argument(
        "--candidates-output",
        default="scratch/weekly/blocking_candidates.jsonl",
    )
    score_candidates_parser.add_argument("--scores-output", default="scratch/weekly/scores.jsonl")
    score_candidates_parser.add_argument("--stories-output", default="scratch/weekly/stories.jsonl")
    score_candidates_parser.add_argument("--manifest", default="scratch/weekly/manifest.json")
    score_candidates_parser.add_argument(
        "--gold-snapshot",
        default="eval/gold/headlines_snapshot.jsonl",
    )
    score_candidates_parser.add_argument("--gold-pairs", default="eval/gold/pairs.jsonl")
    score_candidates_parser.add_argument("--gold-stories", default="eval/gold/stories.jsonl")
    score_candidates_parser.add_argument("--splits", default="eval/gold/splits.json")
    score_candidates_parser.add_argument("--gbm", default="models/gbm.txt")
    score_candidates_parser.add_argument("--calibrator", default="models/calibrator.json")
    score_candidates_parser.add_argument("--model-card", default="models/model_card.json")
    score_candidates_parser.add_argument(
        "--primary-cache",
        default="~/.cache/hst/phase4-minilm.json",
    )
    score_candidates_parser.add_argument(
        "--secondary-cache",
        default="~/.cache/hst/phase4-secondary.json",
    )
    score_candidates_parser.add_argument(
        "--primary-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    score_candidates_parser.add_argument(
        "--secondary-model",
        default="sentence-transformers/paraphrase-MiniLM-L3-v2",
    )
    score_candidates_parser.set_defaults(handler=run_labeling_score_candidates_command)
    weak_parser = labeling_subparsers.add_parser("weak")
    weak_parser.add_argument("--snapshot", default="eval/gold/headlines_snapshot.jsonl")
    weak_parser.add_argument("--output", default="eval/gold/weak_pairs.jsonl")
    weak_parser.set_defaults(handler=run_labeling_weak_command)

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
    pair_parser.add_argument(
        "--weekly-manifest",
        default=None,
        help=(
            "weekly label manifest (eval/weekly/manifest.jsonl); adds earlier weeks' labels to "
            "group-split training and scores the candidate on the latest week's random audit"
        ),
    )
    pair_parser.set_defaults(handler=run_eval_pair_command)
    stack_parser = eval_subparsers.add_parser("stack")
    stack_parser.add_argument("--pairs", default="eval/gold/pairs.jsonl")
    stack_parser.add_argument("--stories", default="eval/gold/stories.jsonl")
    stack_parser.add_argument("--snapshot", default="eval/gold/headlines_snapshot.jsonl")
    stack_parser.add_argument("--splits", default="eval/gold/splits.json")
    stack_parser.add_argument("--relabels", default="eval/gold/agreement_relabel.jsonl")
    stack_parser.add_argument(
        "--candidates",
        default="eval/gold/blocking_candidates.jsonl",
    )
    stack_parser.add_argument(
        "--cross-encoder-scores",
        default="scratch/cross_encoder_oof_complete/cross_encoder_scores.jsonl",
    )
    stack_parser.add_argument(
        "--cross-encoder-model-card",
        default="scratch/cross_encoder_oof_complete/model_card.json",
    )
    stack_parser.add_argument(
        "--candidate-scores",
        default="scratch/cross_encoder_oof_complete/stack/phase6_candidate_scores.jsonl",
    )
    stack_parser.add_argument(
        "--inference-benchmark",
        default="scratch/cross_encoder_oof_complete/stack/phase6_inference_benchmark.json",
    )
    stack_parser.add_argument("--model-card", default="models/model_card.json")
    stack_parser.add_argument("--metrics", default="eval/gold/metrics.json")
    stack_parser.add_argument(
        "--output",
        default="scratch/cross_encoder_oof_complete/stack",
    )
    stack_parser.add_argument(
        "--embedding-cache",
        default="~/.cache/hst/embedding-cache.json",
    )
    stack_parser.add_argument(
        "--secondary-embedding-cache",
        default="~/.cache/hst/phase4-secondary.json",
    )
    stack_parser.add_argument(
        "--primary-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    stack_parser.add_argument(
        "--secondary-model",
        default="sentence-transformers/paraphrase-MiniLM-L3-v2",
    )
    stack_parser.add_argument("--bootstrap", type=int, default=1000)
    stack_parser.set_defaults(handler=run_eval_stack_command)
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
    learning_curve_parser = eval_subparsers.add_parser("learning-curve")
    learning_curve_parser.add_argument("--pairs", default="eval/gold/pairs.jsonl")
    learning_curve_parser.add_argument(
        "--candidates",
        default="eval/gold/blocking_candidates.jsonl",
    )
    learning_curve_parser.add_argument(
        "--snapshot",
        default="eval/gold/headlines_snapshot.jsonl",
    )
    learning_curve_parser.add_argument("--stories", default="eval/gold/stories.jsonl")
    learning_curve_parser.add_argument("--metrics", default="eval/gold/metrics.json")
    learning_curve_parser.add_argument("--repeats", type=int, default=5)
    learning_curve_parser.add_argument("--seed", type=int, default=1337)
    learning_curve_parser.add_argument(
        "--embedding-cache",
        default="~/.cache/hst/phase4-minilm.json",
    )
    learning_curve_parser.add_argument(
        "--secondary-embedding-cache",
        default="~/.cache/hst/phase4-secondary.json",
    )
    learning_curve_parser.add_argument(
        "--primary-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    learning_curve_parser.add_argument(
        "--secondary-model",
        default="sentence-transformers/paraphrase-MiniLM-L3-v2",
    )
    learning_curve_parser.set_defaults(handler=run_eval_learning_curve_command)
    drift_parser = eval_subparsers.add_parser("drift")
    drift_parser.add_argument("--snapshot", default="eval/gold/headlines_snapshot.jsonl")
    drift_parser.add_argument("--stories", default="eval/gold/stories.jsonl")
    drift_parser.add_argument("--splits", default="eval/gold/splits.json")
    drift_parser.add_argument("--metrics", default="eval/gold/metrics.json")
    drift_parser.add_argument("--training-vocabulary")
    drift_parser.add_argument("--singleton")
    drift_parser.add_argument(
        "--embedding-cache",
        default="~/.cache/hst/phase4-minilm.json",
    )
    drift_parser.add_argument(
        "--model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    drift_parser.add_argument("--pairs", default="eval/gold/pairs.jsonl")
    drift_parser.add_argument(
        "--secondary-embedding-cache",
        default="~/.cache/hst/phase4-secondary.json",
    )
    drift_parser.add_argument(
        "--secondary-model",
        default="sentence-transformers/paraphrase-MiniLM-L3-v2",
    )
    drift_parser.add_argument("--rolling-weeks", type=int, default=2)
    drift_parser.add_argument("--bootstrap", type=int, default=1000)
    drift_parser.set_defaults(handler=run_eval_drift_command)
    weak_ablation_parser = eval_subparsers.add_parser("weak-ablation")
    weak_ablation_parser.add_argument("--pairs", default="eval/gold/pairs.jsonl")
    weak_ablation_parser.add_argument("--stories", default="eval/gold/stories.jsonl")
    weak_ablation_parser.add_argument(
        "--snapshot", default="eval/gold/headlines_snapshot.jsonl"
    )
    weak_ablation_parser.add_argument("--splits", default="eval/gold/splits.json")
    weak_ablation_parser.add_argument("--weak-pairs", default="eval/gold/weak_pairs.jsonl")
    weak_ablation_parser.add_argument("--metrics", default="eval/gold/metrics.json")
    weak_ablation_parser.add_argument("--bootstrap", type=int, default=2000)
    weak_ablation_parser.add_argument(
        "--embedding-cache", default="~/.cache/hst/phase4-minilm.json"
    )
    weak_ablation_parser.add_argument(
        "--secondary-embedding-cache", default="~/.cache/hst/phase4-secondary.json"
    )
    weak_ablation_parser.add_argument(
        "--primary-model", default="sentence-transformers/all-MiniLM-L6-v2"
    )
    weak_ablation_parser.add_argument(
        "--secondary-model", default="sentence-transformers/paraphrase-MiniLM-L3-v2"
    )
    weak_ablation_parser.set_defaults(handler=run_eval_weak_ablation_command)
    temporal_drift_parser = eval_subparsers.add_parser("temporal-drift")
    temporal_drift_parser.add_argument(
        "--manifest",
        default="eval/weekly/manifest.jsonl",
    )
    temporal_drift_parser.add_argument("--metrics", default="eval/gold/metrics.json")
    temporal_drift_parser.add_argument("--rolling-weeks", type=int, default=2)
    temporal_drift_parser.add_argument("--bootstrap", type=int, default=1000)
    temporal_drift_parser.add_argument("--seed", type=int, default=1337)
    temporal_drift_parser.add_argument(
        "--embedding-cache",
        default="~/.cache/hst/phase4-minilm.json",
    )
    temporal_drift_parser.add_argument(
        "--secondary-embedding-cache",
        default="~/.cache/hst/phase4-secondary.json",
    )
    temporal_drift_parser.add_argument(
        "--primary-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    temporal_drift_parser.add_argument(
        "--secondary-model",
        default="sentence-transformers/paraphrase-MiniLM-L3-v2",
    )
    temporal_drift_parser.set_defaults(handler=run_eval_temporal_drift_command)
    errors_parser = eval_subparsers.add_parser("errors")
    errors_parser.add_argument("--errors", default="eval/errors.csv")
    errors_parser.add_argument("--model-card", default="models/model_card.json")
    errors_parser.add_argument("--metrics", default="eval/gold/metrics.json")
    errors_parser.set_defaults(handler=run_eval_errors_command)
    live_audit_parser = eval_subparsers.add_parser("live-audit")
    live_audit_parser.add_argument("--manifest", default="eval/weekly/manifest.jsonl")
    live_audit_parser.add_argument("--metrics", default="eval/gold/metrics.json")
    live_audit_parser.add_argument("--gbm", default="models/gbm.txt")
    live_audit_parser.add_argument("--calibrator", default="models/calibrator.json")
    live_audit_parser.add_argument("--model-card", default="models/model_card.json")
    live_audit_parser.add_argument("--bootstrap", type=int, default=1000)
    live_audit_parser.add_argument("--embedding-cache", default="~/.cache/hst/phase4-minilm.json")
    live_audit_parser.add_argument(
        "--secondary-embedding-cache", default="~/.cache/hst/phase4-secondary.json"
    )
    live_audit_parser.set_defaults(handler=run_eval_live_audit_command)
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
