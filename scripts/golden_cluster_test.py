"""Regenerate or verify the fixed production-clustering golden file."""

import argparse
import json
from pathlib import Path

from hst.cluster import cluster_headlines


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--golden",
        default="tests/fixtures/golden_clusters.json",
    )
    parser.add_argument("--regenerate", action="store_true")
    args = parser.parse_args()
    path = Path(args.golden)
    if args.regenerate:
        payload = {
            "ids": ["h1", "h2", "h3", "h4"],
            "pairs": [
                {"a_id": "h1", "b_id": "h2", "probability": 0.90},
                {"a_id": "h2", "b_id": "h3", "probability": 0.10},
                {"a_id": "h3", "b_id": "h4", "probability": 0.90},
            ],
            "tau": 0.5,
            "clusters": [["h1", "h2"], ["h3", "h4"]],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"regenerated {path}")
        return 0
    payload = json.loads(path.read_text(encoding="utf-8"))
    actual = cluster_headlines(
        payload["ids"],
        payload["pairs"],
        float(payload["tau"]),
        method="average",
    )
    if actual != payload["clusters"]:
        raise SystemExit(
            f"golden cluster mismatch: expected {payload['clusters']}, got {actual}"
        )
    print(f"golden cluster match: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
