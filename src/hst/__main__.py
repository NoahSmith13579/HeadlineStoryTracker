import argparse
from pathlib import Path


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
    clusters = cluster_headlines(ids, candidates, settings["tau_baseline"])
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
    cluster_parser.set_defaults(handler=run_cluster_command)
    publish_parser = subparsers.choices["publish"]
    publish_parser.add_argument("--data-dir", default="data")
    publish_parser.add_argument("--embeddings", default="data/state/embeddings.npy")
    publish_parser.add_argument("--cluster-output", default="data/state/clusters.json")
    publish_parser.add_argument("--site-dir", default="site")
    publish_parser.set_defaults(handler=run_publish_command)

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
