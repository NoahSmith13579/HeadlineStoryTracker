import json
from argparse import Namespace

import numpy as np
import yaml

from hst.__main__ import run_cluster_command, run_eval_cluster_command
from hst.config import learned_threshold

SETTINGS = {
    "seed": 1337, "window_hours": 72, "blocking_k": 15, "tau_baseline": 0.65,
    "tau_cluster": 0.5, "tau_gbm": 0.7, "id_match_min_jaccard": 0.5,
    "story_death_hours": 72, "active_model": "baseline",
}


def test_learned_threshold_falls_back_to_the_shared_settings():
    assert learned_threshold(SETTINGS) == 0.7
    assert learned_threshold({"tau_cluster": 0.5, "tau_baseline": 0.65}) == 0.5
    assert learned_threshold({"tau_baseline": 0.65}) == 0.65


def test_live_and_shadow_clusters_use_their_own_thresholds(tmp_path, monkeypatch):
    (tmp_path / "headlines").mkdir()
    rows = [
        {
            "id": headline_id, "source_id": "test", "title_raw": headline_id,
            "title_clean": headline_id, "url": f"https://example.com/{headline_id}",
            "url_canonical": f"https://example.com/{headline_id}",
            "published_at": "2026-12-01T00:00:00Z", "published_at_source": "feed",
            "first_seen_at": "2026-12-01T00:00:00Z", "lang": "en", "dup_of": None,
        }
        for headline_id in ("a", "b")
    ]
    (tmp_path / "headlines" / "2026-12-01.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    (tmp_path / "settings.yaml").write_text(yaml.safe_dump(SETTINGS), encoding="utf-8")
    # Cosine and GBM both score the pair 0.6: above tau_cluster, below tau_gbm.
    np.save(tmp_path / "e.npy", np.array([[1.0, 0.0], [0.6, 0.8]], dtype=np.float32))
    (tmp_path / "e.npy.ids.json").write_text('["a", "b"]', encoding="utf-8")
    for name in ("gbm.txt", "calibrator.json", "gold.jsonl"):
        (tmp_path / name).touch()
    monkeypatch.setattr(
        "hst.inference.load_gbm_candidate_scorer",
        lambda *_args, **_kwargs: lambda pairs: [0.6] * len(pairs),
    )
    args = Namespace(
        data_dir=str(tmp_path), embeddings=str(tmp_path / "e.npy"),
        state=str(tmp_path / "state" / "stories_state.json"),
        settings=str(tmp_path / "settings.yaml"), output=str(tmp_path / "out.json"),
        gbm=str(tmp_path / "gbm.txt"), calibrator=str(tmp_path / "calibrator.json"),
        snapshot=str(tmp_path / "gold.jsonl"),
    )
    assert run_cluster_command(args) == 0
    assert len(json.loads((tmp_path / "out.json").read_text())["clusters"]) == 1
    shadow = json.loads(next((tmp_path / "state" / "shadow").glob("*.json")).read_text())
    assert (shadow["baseline_n_clusters"], shadow["learned_n_clusters"]) == (1, 2)

    # Without the unpublished gold titles, background scoring is skipped, not a failure.
    for path in (tmp_path / "state" / "shadow").glob("*.json"):
        path.unlink()
    args.snapshot = str(tmp_path / "absent.jsonl")
    assert run_cluster_command(args) == 0
    assert not list((tmp_path / "state" / "shadow").glob("*.json"))
    assert json.loads((tmp_path / "out.json").read_text())["fallback"] is False


def test_eval_cluster_never_changes_the_live_threshold(tmp_path, monkeypatch):
    for name in ("stories", "snapshot", "candidates", "pairs"):
        (tmp_path / name).touch()
    for name in ("splits", "card", "metrics"):
        (tmp_path / name).write_text("{}", encoding="utf-8")
    (tmp_path / "settings").write_text(yaml.safe_dump(SETTINGS), encoding="utf-8")
    monkeypatch.setattr("hst.embed.encode_titles", lambda *_args, **_kwargs: [])
    monkeypatch.setattr("hst.cluster.export_chaining_cases", lambda *_args, **_kwargs: [])
    monkeypatch.setattr("hst.eval.phase5.evaluate_phase5", lambda *_args, **_kwargs: {
        "tau_gbm": 0.9, "n_group_test_headlines": 0, "n_temporal_holdout_headlines": 0,
    })
    paths = {
        name: str(tmp_path / name)
        for name in ("stories", "snapshot", "candidates", "pairs", "splits", "metrics",
                     "settings", "chaining")
    }
    assert run_eval_cluster_command(Namespace(
        **paths, model_card=str(tmp_path / "card"), bootstrap=1, embedding_cache="",
        secondary_embedding_cache="", primary_model="", secondary_model="",
    )) == 0
    assert yaml.safe_load((tmp_path / "settings").read_text()) == {**SETTINGS, "tau_gbm": 0.9}
