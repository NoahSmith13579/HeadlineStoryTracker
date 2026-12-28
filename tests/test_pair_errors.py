import csv

from hst.eval.run_eval import export_pair_errors


def test_error_export_preserves_review_causes_for_same_error(tmp_path):
    output = tmp_path / "errors.csv"
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "error_type", "a_id", "b_id", "a_title", "b_title",
                "score", "a_source", "b_source", "time_gap_hours",
                "decision_threshold", "cause",
            ],
        )
        writer.writeheader()
        writer.writerow({
            "error_type": "false_positive",
            "a_id": "headline-a",
            "b_id": "headline-b",
            "cause": "same topic, different event",
        })

    export_pair_errors(
        [{
            "a_id": "headline-a",
            "b_id": "headline-b",
            "label": 0,
        }],
        {
            "headline-a": {"title_clean": "A", "source_id": "one"},
            "headline-b": {"title_clean": "B", "source_id": "two"},
        },
        [0.8],
        output,
    )

    with output.open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["cause"] == "same topic, different event"
