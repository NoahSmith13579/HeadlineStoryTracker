import numpy as np

from hst.eval.phase6 import evaluate_phase6_clusters, fit_and_evaluate_phase6_stack


def test_phase6_stack_appends_oof_scores_and_reports_held_out_metrics():
    labels = [index % 2 for index in range(40)]

    def make_pairs(start, count):
        return [
            {
                "pair_id": f"pair-{start + index}",
                "a_id": f"headline-{start + index}-a",
                "b_id": f"headline-{start + index}-b",
                "label": labels[(start + index) % len(labels)],
            }
            for index in range(count)
        ]

    train_pairs = make_pairs(0, 40)
    validation_pairs = make_pairs(40, 20)
    test_pairs = make_pairs(60, 20)
    all_pairs = [*train_pairs, *validation_pairs, *test_pairs]
    stories = {
        headline_id: headline_id
        for pair in all_pairs
        for headline_id in (pair["a_id"], pair["b_id"])
    }

    def make_features(pairs):
        y = np.asarray([pair["label"] for pair in pairs], dtype=float)
        return np.column_stack((y, 1.0 - y))

    def make_scores(pairs):
        return [0.85 if pair["label"] else 0.15 for pair in pairs]

    result = fit_and_evaluate_phase6_stack(
        make_features(train_pairs),
        make_features(validation_pairs),
        make_features(test_pairs),
        make_scores(train_pairs),
        make_scores(validation_pairs),
        make_scores(test_pairs),
        train_pairs,
        validation_pairs,
        test_pairs,
        stories,
        {"n_estimators": 5, "verbosity": -1, "seed": 1337},
        clean_test_indices=list(range(len(test_pairs))),
        n_bootstrap=10,
    )

    assert result["base_model"].model.n_features_in_ == 2
    assert result["stacked_model"].model.n_features_in_ == 3
    assert result["report"]["n_oof_train_pairs"] == len(train_pairs)
    assert result["report"]["group_test"]["lightgbm_stacked"]["n"] == len(test_pairs)


def test_phase6_cluster_metrics_tune_on_validation_and_cover_clean_test():
    validation_ids = ["va1", "va2", "vb1", "vc1"]
    validation_labels = ["story-a", "story-a", "story-b", "story-c"]
    validation_candidates = [
        {"a_id": "va1", "b_id": "va2"},
        {"a_id": "va1", "b_id": "vb1"},
        {"a_id": "vb1", "b_id": "vc1"},
    ]
    test_ids = ["ta1", "ta2", "tb1", "tc1"]
    test_labels = ["story-a", "story-a", "story-b", "story-c"]
    test_candidates = [
        {"a_id": "ta1", "b_id": "ta2"},
        {"a_id": "ta1", "b_id": "tb1"},
        {"a_id": "tb1", "b_id": "tc1"},
    ]
    validation_scores = {
        method: [0.9, 0.1, 0.1]
        for method in ("cross_encoder_alone", "lightgbm_alone", "lightgbm_stacked")
    }
    test_scores = {
        method: [0.9, 0.1, 0.1]
        for method in ("cross_encoder_alone", "lightgbm_alone", "lightgbm_stacked")
    }

    report = evaluate_phase6_clusters(
        validation_ids,
        validation_labels,
        validation_candidates,
        validation_scores,
        test_ids,
        test_labels,
        test_candidates,
        test_scores,
        test_ids,
        n_bootstrap=20,
    )

    assert report["n_validation_candidates"] == 3
    assert report["n_group_test_headlines"] == 4
    assert report["n_clean_group_test_headlines"] == 4
    assert report["group_test"]["lightgbm_stacked"]["b_cubed_f1"] == 1
    assert report["clean_subset"]["lightgbm_stacked"]["b_cubed_f1"] == 1
