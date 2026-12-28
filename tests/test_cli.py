import subprocess
import sys


def test_help_lists_subcommands():
    result = subprocess.run(
        [sys.executable, "-m", "hst", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    for command in (
        "ingest",
        "embed",
        "cluster",
        "publish",
        "cross-encoder",
        "phase6-benchmark",
        "train-cross-encoder",
        "labeling",
        "eval",
    ):
        assert command in result.stdout


def test_eval_help_lists_stack_command():
    result = subprocess.run(
        [sys.executable, "-m", "hst", "eval", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "stack" in result.stdout


def test_phase6_benchmark_help_lists_latency_controls():
    result = subprocess.run(
        [sys.executable, "-m", "hst", "phase6-benchmark", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--latency-pairs" in result.stdout
    assert "--latency-repeats" in result.stdout
