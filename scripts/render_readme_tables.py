"""Fill the generated tables in README.md and docs/DATASHEET.md from committed result files.

Each table sits between ``<!-- table:NAME -->`` and ``<!-- /table:NAME -->``. Run without
arguments to rewrite them, or with ``--check`` to fail when a table is out of date.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = ("README.md", "docs/DATASHEET.md")
GOLD = ROOT / "eval" / "gold"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def markdown(headers: list[str], rows: list[list[str]]) -> str:
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def number(value: float | None, interval: list[float] | None = None, *, sign: bool = False) -> str:
    if value is None:
        return "n/a"
    style = "+.3f" if sign else ".3f"
    # Adding 0.0 turns a rounded "-0.000" into "0.000".
    text = format(round(value, 3) + 0.0, style)
    if interval:
        low, high = (round(bound, 3) + 0.0 for bound in interval)
        text += f" [{format(low, style)}, {format(high, style)}]"
    return text


def percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def pair_results(metrics: dict[str, Any]) -> str:
    pair = metrics["pair_level"]["group_test"]
    stack = metrics.get("cross_encoder_level")  # absent until it is retrained on current labels
    rows = []
    for name, key in (
        ("Cosine similarity (live)", "tuned_cosine_baseline"),
        ("TF-IDF", "tfidf_baseline"),
        ("Logistic regression", "logistic_regression"),
    ):
        method = pair["methods"][key]
        ranking = number(method["average_precision"], method["ci_95"]["average_precision"])
        rows.append([name, ranking, "n/a", "n/a"])
    learned = [("LightGBM", pair["raw_ranking"]["lightgbm_calibrated"],
                pair["methods"]["lightgbm_calibrated"])]
    if stack:
        learned += [
            (name, stack["raw_ranking"][key], stack["group_test"][key])
            for name, key in (("Cross-encoder", "cross_encoder_alone"),
                              ("LightGBM + cross-encoder", "lightgbm_stacked"))
        ]
    for name, raw, calibrated in learned:
        difference = raw["difference_vs_cosine"]
        rows.append([
            name,
            number(raw["average_precision"], raw["ci_95"]),
            number(difference["average_precision_difference"], difference["ci_95"], sign=True),
            number(calibrated["average_precision"], calibrated["ci_95"]["average_precision"]),
        ])
    return markdown(
        ["Method", "PR-AUC", "Difference from cosine", "PR-AUC after calibration"], rows
    )


def cluster_results(metrics: dict[str, Any]) -> str:
    group = metrics["cluster_level"]["methods"]["group_test"]
    stack = metrics.get("cross_encoder_level")
    offline = stack["cluster_evaluation"]["group_test"] if stack else {}
    return markdown(["Method", "B-cubed F1", "ARI"], [
        [name, number(row["b_cubed_f1"], row["b_cubed_f1_ci"]), number(row["ari"], row["ari_ci"])]
        for name, row in (
            ("Cosine, average linkage (live)", group["cosine_average"]),
            ("LightGBM, average linkage", group["lightgbm_average"]),
            ("LightGBM, single linkage", group["lightgbm_single"]),
            ("Cross-encoder, average linkage", offline.get("cross_encoder_alone")),
            ("LightGBM + cross-encoder, average linkage", offline.get("lightgbm_stacked")),
            ("Near-exact titles", group["near_exact_average"]),
            ("HDBSCAN", group["hdbscan"]),
            ("TF-IDF, average linkage", group["tfidf_average"]),
        )
        if row
    ])


def ablations(metrics: dict[str, Any]) -> str:
    names = {"semantic": "Embeddings", "lexical": "Word overlap", "entities": "Names",
             "numbers": "Numbers", "time": "Timing", "source": "Source"}
    changes = {
        names[key]: row["change_vs_full"]
        for key, row in metrics["ablations"]["group_test"].items()
    }
    ordered = sorted(changes.items(), key=lambda item: item[1]["average_precision_difference"])
    return markdown(["Feature group removed", "Change in PR-AUC"], [
        [name, number(row["average_precision_difference"], row["ci_95"], sign=True)]
        for name, row in ordered
    ])


def calibration(metrics: dict[str, Any]) -> str:
    return markdown(["Test set", "Calibration error before", "Calibration error after"], [
        [name, number(row["uncalibrated"]["ece"]), number(row["ece"])]
        for name, row in (
            ("Held-out stories", metrics["calibration"]["group_test"]),
            ("Final week", metrics["calibration"]["temporal_holdout"]),
        )
    ])


def errors(metrics: dict[str, Any]) -> str:
    report = metrics["error_taxonomy"]
    table = markdown(["Cause", "Wrongly matched", "Missed match"], [
        [row["cause"], str(row["false_positive"]), str(row["false_negative"])]
        for row in report["causes"]
    ])
    if report["n_unreviewed"]:
        table += f"\n\n{report['n_unreviewed']} of {report['n']} mistakes are not sorted yet."
    return table


def learning_curve(metrics: dict[str, Any]) -> str:
    curve = metrics["learning_curve"]
    return markdown(["Share of training stories", "Random stories", "Most uncertain first"], [
        [f"{float(share) * 100:.0f}%"] + [
            number(curve[arm][share]["value"], curve[arm][share]["ci_95"])
            for arm in ("random", "uncertainty")
        ]
        for share in curve["random"]
    ])


def drift(metrics: dict[str, Any]) -> str:
    gold = metrics["drift"]["gold_weeks"]
    rows = []
    for week, cosine in gold["baseline"]["weeks"].items():
        row = [week, number(cosine["value"], cosine["ci_95"])]
        for protocol in ("frozen", "expanding"):
            result = gold["protocols"][protocol]["weeks"].get(week)
            row.append(number(result["value"], result["ci_95"]) if result else "n/a")
        rows.append(row)
    headers = ["Week", "Cosine", "Trained on the first week only", "Retrained every week"]
    return markdown(headers, rows)


def live_audit(metrics: dict[str, Any]) -> str:
    def cell(row: dict[str, Any]) -> str:
        return number(row["value"], row["ci_95"])

    audit = metrics["live_audit"]
    rows = [[row["week"], row] for row in audit["weeks"]] + [["All weeks", audit["overall"]]]
    return markdown(["Week", "Random pairs", "Precision", "Recall"], [
        [name, str(row["n"]), cell(row["precision"]), cell(row["recall"])] for name, row in rows
    ])


def label_quality(metrics: dict[str, Any]) -> str:
    agreement, blocking = metrics["agreement"], metrics["blocking_recall"]
    weak = metrics["weak_label_audit"]
    return markdown(["Check", "Result", "n"], [
        ["Relabeling agreement",
         number(agreement["raw_agreement"], agreement["raw_agreement_ci"]), str(agreement["n"])],
        ["Relabeling agreement, Cohen's kappa",
         number(agreement["cohens_kappa"], agreement["cohens_kappa_ci"]), str(agreement["n"])],
        ["Same-story pairs found by the candidate search",
         number(blocking["value"], blocking["ci_95"]), str(blocking["n"])],
        ["Precision of automatic weak labels", number(weak["value"], weak["ci_95"]),
         str(weak["n"])],
    ])


def gold_set(_: dict[str, Any]) -> str:
    summary = json.loads((GOLD / "snapshot_summary.json").read_text(encoding="utf-8"))
    stories = read_jsonl(GOLD / "stories.jsonl")
    pairs = read_jsonl(GOLD / "pairs.jsonl")
    seed = {frozenset(row["headline_ids"]) for row in read_jsonl(GOLD / "stories_seed.jsonl")}
    unchanged = [row for row in stories if frozenset(row["headline_ids"]) in seed]
    grouped = [row for row in stories if len(row["headline_ids"]) > 1]
    grouped_unchanged = sum(len(row["headline_ids"]) > 1 for row in unchanged)
    sizes = [len(row["headline_ids"]) for row in stories]
    matches = [size * (size - 1) // 2 for size in sizes]
    labels = Counter(row["label"] for row in pairs)
    return markdown(["Property", "Value"], [
        ["Headlines", f"{summary['headlines']:,}"],
        ["Feeds represented", str(len(summary["by_source"]))],
        ["Headline dates", f"{summary['first_date']} to {summary['last_date']}"],
        ["Stories", str(len(stories))],
        ["Stories with one headline", f"{sizes.count(1)} ({percent(sizes.count(1) / len(sizes))})"],
        ["Largest story", f"{max(sizes)} headlines"],
        ["Share of within-story pairs from the largest story",
         percent(max(matches) / sum(matches))],
        ["Stories marked as roundups", str(sum(row["roundup"] for row in stories))],
        ["Stories marked ambiguous", str(sum(row["ambiguous"] for row in stories))],
        ["Stories identical to the cosine starting point",
         f"{len(unchanged)} ({percent(len(unchanged) / len(stories))})"],
        ["Multi-headline stories identical to it", f"{grouped_unchanged} of {len(grouped)}"],
        ["Stories carrying the tool's reviewed flag",
         str(sum(bool(row.get("reviewed")) for row in stories))],
        ["Labeled pairs", f"{len(pairs):,}"],
        ["Same-story pairs", f"{labels[1]:,} ({percent(labels[1] / len(pairs))})"],
    ])


def gold_splits(_: dict[str, Any]) -> str:
    splits = json.loads((GOLD / "splits.json").read_text(encoding="utf-8"))
    group, final = splits["group"], splits["temporal"]
    return markdown(["Split", "Part", "Stories", "Pairs"], [
        ["By story", part.capitalize(), str(len(group[f"{part}_story_ids"])),
         f"{len(group[f'{part}_pair_ids']):,}"]
        for part in ("train", "validation", "test")
    ] + [
        ["By time", name, str(len(final[f"{part}_story_ids"])),
         f"{len(final[f'{part}_pair_ids']):,}"]
        for name, part in (("Earlier weeks", "train"), ("Final week", "test"))
    ])


def gold_sources(_: dict[str, Any]) -> str:
    summary = json.loads((GOLD / "snapshot_summary.json").read_text(encoding="utf-8"))
    counts = summary["by_source"]
    return markdown(["Feed", "Headlines"], [
        [f"`{source}`", str(count)]
        for source, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    ])


def weekly_labels(_: dict[str, Any]) -> str:
    rows = read_jsonl(ROOT / "eval" / "weekly" / "manifest.jsonl")
    return markdown(["Week", "Labeled pairs", "Random", "Uncertain"], [
        [row["week"], str(row["n_labeled"]), str(row["n_random"]), str(row["n_uncertain"])]
        for row in rows
    ])


TABLES: dict[str, Callable[[dict[str, Any]], str]] = {
    function.__name__: function
    for function in (
        pair_results, cluster_results, ablations, calibration, errors, learning_curve, drift,
        live_audit, label_quality, gold_set, gold_splits, gold_sources, weekly_labels,
    )
}


def render(text: str, metrics: dict[str, Any]) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in TABLES:
            raise ValueError(f"unknown table: {name}")
        return f"<!-- table:{name} -->\n{TABLES[name](metrics)}\n<!-- /table:{name} -->"

    return re.sub(r"<!-- table:(\w+) -->\n.*?<!-- /table:\1 -->", replace, text, flags=re.DOTALL)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if any table is out of date")
    args = parser.parse_args()
    metrics = json.loads((GOLD / "metrics.json").read_text(encoding="utf-8"))
    stale = []
    for name in DOCUMENTS:
        path = ROOT / name
        text = path.read_text(encoding="utf-8")
        updated = render(text, metrics)
        if updated == text:
            continue
        stale.append(name)
        if not args.check:
            path.write_text(updated, encoding="utf-8")
    if args.check and stale:
        print(f"out of date: {', '.join(stale)}; run python scripts/render_readme_tables.py")
        return 1
    print(f"tables {'current' if args.check else 'rendered'} in {', '.join(DOCUMENTS)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
