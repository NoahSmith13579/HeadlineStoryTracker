"""Local training orchestration for the Phase 6 cross-encoder."""

from __future__ import annotations

import gc
import hashlib
import json
import random
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from hst.models.cross_encoder import grouped_oof_scores, validate_oof_scores


def _training_example(
    pair: Mapping[str, Any],
    headlines: Mapping[str, Mapping[str, Any]],
) -> tuple[str, str, int]:
    try:
        first = str(headlines[pair["a_id"]]["title_clean"])
        second = str(headlines[pair["b_id"]]["title_clean"])
    except KeyError as error:
        raise ValueError(f"pair has no headline title: {error.args[0]}") from error
    label = int(pair["label"])
    if label not in (0, 1):
        raise ValueError("cross-encoder labels must be binary")
    return first, second, label


def _score_model(
    model: Any,
    pairs: Sequence[Mapping[str, Any]],
    headlines: Mapping[str, Mapping[str, Any]],
    *,
    batch_size: int,
) -> np.ndarray:
    if not pairs:
        return np.empty(0, dtype=np.float64)
    examples = [_training_example(pair, headlines) for pair in pairs]
    predictions = model.predict(
        [(first, second) for first, second, _label in examples],
        batch_size=batch_size,
        show_progress_bar=False,
    )
    logits = np.asarray(predictions, dtype=np.float64).reshape(-1)
    scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -709.0, 709.0)))
    if len(scores) != len(pairs) or not np.isfinite(scores).all():
        raise ValueError("cross-encoder returned invalid prediction scores")
    return np.clip(scores, 0.0, 1.0)


def _fit_model(
    train_pairs: Sequence[Mapping[str, Any]],
    validation_pairs: Sequence[Mapping[str, Any]],
    headlines: Mapping[str, Mapping[str, Any]],
    *,
    model_name: str,
    output_dir: Path,
    seed: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    patience: int,
    max_length: int,
    device: str,
    save_model: bool = True,
) -> tuple[Any, dict[str, Any]]:
    try:
        import torch
        from sentence_transformers import CrossEncoder
        from sklearn.metrics import average_precision_score
    except ImportError as error:
        raise RuntimeError(
            "Local cross-encoder training requires compatible torch, "
            "sentence-transformers, and scikit-learn installations"
        ) from error

    if not train_pairs or not validation_pairs:
        raise ValueError("cross-encoder training and validation sets must be non-empty")
    train_examples = [_training_example(pair, headlines) for pair in train_pairs]
    validation_labels = np.asarray(
        [int(pair["label"]) for pair in validation_pairs],
        dtype=np.int64,
    )
    if len(np.unique([example[2] for example in train_examples])) != 2:
        raise ValueError("cross-encoder training set must contain both labels")
    if len(np.unique(validation_labels)) != 2:
        raise ValueError("cross-encoder validation set must contain both labels")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = CrossEncoder(
        model_name,
        num_labels=1,
        max_length=max_length,
        device=device,
    )
    optimizer = torch.optim.AdamW(model.model.parameters(), lr=learning_rate)
    loss_function = torch.nn.BCEWithLogitsLoss()
    best_average_precision = -1.0
    best_state: dict[str, Any] | None = None
    best_epoch = 0
    epochs_without_improvement = 0
    epoch_losses: list[float] = []
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.model.train()
        permutation = torch.randperm(len(train_examples)).tolist()
        total_loss = 0.0
        batches = 0
        for offset in range(0, len(permutation), batch_size):
            batch = [train_examples[index] for index in permutation[offset:offset + batch_size]]
            tokenized = model.tokenizer(
                [(first, second) for first, second, _label in batch],
                padding=True,
                truncation="longest_first",
                max_length=max_length,
                return_tensors="pt",
            )
            tokenized = {key: value.to(model.device) for key, value in tokenized.items()}
            labels = torch.tensor(
                [label for _first, _second, label in batch],
                dtype=torch.float32,
                device=model.device,
            )
            optimizer.zero_grad(set_to_none=True)
            logits = model.model(**tokenized).logits.reshape(-1)
            loss = loss_function(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach().cpu())
            batches += 1

        model.model.eval()
        validation_scores = _score_model(
            model,
            validation_pairs,
            headlines,
            batch_size=batch_size,
        )
        average_precision = float(
            average_precision_score(validation_labels, validation_scores)
        )
        epoch_losses.append(total_loss / max(batches, 1))
        if average_precision > best_average_precision:
            best_average_precision = average_precision
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if best_state is None:
        raise RuntimeError("cross-encoder training did not produce a best checkpoint")
    model.model.load_state_dict(best_state)
    model.model.eval()
    if save_model:
        output_dir.mkdir(parents=True, exist_ok=True)
        model.save(str(output_dir))
    return model, {
        "best_validation_average_precision": best_average_precision,
        "best_epoch": best_epoch,
        "epochs_completed": len(epoch_losses),
        "epoch_training_loss": epoch_losses,
        "training_seconds": float(time.perf_counter() - started),
        "seed": seed,
        "device": str(model.device),
        "n_train_pairs": len(train_pairs),
        "n_validation_pairs": len(validation_pairs),
    }


def train_cross_encoder(
    pairs: Sequence[Mapping[str, Any]],
    headlines: Mapping[str, Mapping[str, Any]],
    story_by_headline: Mapping[str, str],
    split_payload: Mapping[str, Any],
    *,
    output_dir: str | Path,
    model_name: str,
    seeds: Sequence[int] = (1337, 1338, 1339),
    n_folds: int = 5,
    epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    patience: int = 1,
    max_length: int = 128,
    device: str = "auto",
    reuse_final_model: bool = False,
) -> dict[str, Any]:
    """Train seeded final models, leakage-safe OOF models, and write scores/card."""
    if len(seeds) < 1:
        raise ValueError("at least one training seed is required")
    if n_folds < 2:
        raise ValueError("n_folds must be at least two")
    if epochs < 1 or batch_size < 1 or patience < 1 or max_length < 1:
        raise ValueError("epochs, batch size, patience, and max length must be positive")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    try:
        import torch
        from sklearn.metrics import average_precision_score
    except ImportError as error:
        raise RuntimeError("Local training requires torch and scikit-learn") from error

    selected_device = (
        "cuda" if device == "auto" and torch.cuda.is_available()
        else "cpu" if device == "auto"
        else device
    )
    if selected_device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this PyTorch install")

    pairs_by_id = {str(pair["pair_id"]): pair for pair in pairs}
    if len(pairs_by_id) != len(pairs):
        raise ValueError("pair IDs must be unique")
    group_split = split_payload["group"]
    train_ids = set(group_split["train_pair_ids"])
    validation_ids = set(group_split["validation_pair_ids"])
    test_ids = set(group_split["test_pair_ids"])

    def select(pair_ids: set[str]) -> list[Mapping[str, Any]]:
        missing = pair_ids - pairs_by_id.keys()
        if missing:
            raise ValueError(f"fixed split references missing pairs: {sorted(missing)[:5]}")
        return [pairs_by_id[pair_id] for pair_id in sorted(pair_ids)]

    train_pairs = select(train_ids)
    validation_pairs = select(validation_ids)
    group_test_pairs = select(test_ids)
    temporal_test_pairs = select(set(split_payload["temporal"]["test_pair_ids"]))
    train_headline_ids = {
        pair[endpoint]
        for pair in train_pairs
        for endpoint in ("a_id", "b_id")
    }
    train_data_hash = hashlib.sha256(
        json.dumps(
            sorted((pair["pair_id"], pair["label"]) for pair in train_pairs),
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    train_story_map = {
        headline_id: story_by_headline[headline_id]
        for headline_id in train_headline_ids
    }
    for pair in train_pairs + validation_pairs + group_test_pairs + temporal_test_pairs:
        for endpoint in ("a_id", "b_id"):
            if endpoint not in pair or pair[endpoint] not in headlines:
                raise ValueError(f"pair endpoint has no snapshot headline: {pair.get(endpoint)}")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    run_started = time.perf_counter()
    existing_card = None
    if reuse_final_model:
        card_path = destination / "model_card.json"
        if not card_path.exists():
            raise FileNotFoundError(f"cannot reuse missing model card: {card_path}")
        existing_card = json.loads(card_path.read_text(encoding="utf-8"))
        if existing_card.get("training_data_hash") != train_data_hash:
            raise ValueError("existing final model was trained on different training data")
        if existing_card.get("training_seeds") != [int(seed) for seed in seeds]:
            raise ValueError("existing final model card has a different seed list")
        old_protocol = existing_card["training_protocol"]
        for field, value in (
            ("epochs", epochs),
            ("batch_size", batch_size),
            ("learning_rate", learning_rate),
            ("early_stopping_patience", patience),
            ("max_length", max_length),
        ):
            if field in old_protocol and old_protocol[field] != value:
                raise ValueError(f"existing final model uses a different {field}")
        selected_seed = int(existing_card["selected_seed"])
        if selected_seed not in [int(seed) for seed in seeds]:
            raise ValueError("existing selected seed is absent from the requested seeds")
        seed_reports = existing_card["seed_runs"]
    else:
        seed_reports = []
        for seed in seeds:
            model, report = _fit_model(
                train_pairs,
                validation_pairs,
                headlines,
                model_name=model_name,
                output_dir=destination / f"seed_{seed}",
                seed=int(seed),
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                patience=patience,
                max_length=max_length,
                device=selected_device,
            )
            seed_reports.append(report)
            del model
            gc.collect()
            if selected_device.startswith("cuda"):
                torch.cuda.empty_cache()

        best_index = max(
            range(len(seed_reports)),
            key=lambda index: (
                seed_reports[index]["best_validation_average_precision"],
                -int(seeds[index]),
            ),
        )
        selected_seed = int(seeds[best_index])
    fold_number = 0

    def fit_oof_fold(
        train_indices: Sequence[int],
        validation_indices: Sequence[int],
        all_pairs: Sequence[Mapping[str, Any]],
    ) -> Sequence[float]:
        nonlocal fold_number
        fold_number += 1
        fold_train = [all_pairs[index] for index in train_indices]
        fold_held_out = [all_pairs[index] for index in validation_indices]
        fold_seed = 1337 + fold_number
        fold_model, _fold_report = _fit_model(
            fold_train,
            validation_pairs,
            headlines,
            model_name=model_name,
            output_dir=destination / "fold_checkpoints" / f"fold_{fold_number}",
            seed=fold_seed,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            patience=patience,
            max_length=max_length,
            device=selected_device,
            save_model=False,
        )
        scores = _score_model(
            fold_model,
            fold_held_out,
            headlines,
            batch_size=batch_size,
        )
        del fold_model
        gc.collect()
        if selected_device.startswith("cuda"):
            torch.cuda.empty_cache()
        return scores

    oof_scores = grouped_oof_scores(
        train_pairs,
        train_story_map,
        fit_oof_fold,
        n_splits=n_folds,
        seed=1337,
    )
    validate_oof_scores(
        train_pairs,
        train_story_map,
        oof_scores,
    )

    from sentence_transformers import CrossEncoder

    model_path = (
        destination / "final_model"
        if reuse_final_model
        else destination / f"seed_{selected_seed}"
    )
    best_model = CrossEncoder(
        str(model_path),
        num_labels=1,
        max_length=max_length,
        device=selected_device,
    )
    if not reuse_final_model:
        best_model.save(str(destination / "final_model"))
    validation_scores = _score_model(
        best_model,
        validation_pairs,
        headlines,
        batch_size=batch_size,
    )
    group_test_scores = _score_model(
        best_model,
        group_test_pairs,
        headlines,
        batch_size=batch_size,
    )
    temporal_scores = _score_model(
        best_model,
        temporal_test_pairs,
        headlines,
        batch_size=batch_size,
    )

    score_path = destination / "cross_encoder_scores.jsonl"
    with score_path.open("w", encoding="utf-8") as stream:
        for index, pair in enumerate(train_pairs):
            stream.write(json.dumps({
                "pair_id": pair["pair_id"],
                "partition": "train",
                "score_source": "grouped_oof",
                "cross_encoder_score": float(oof_scores[index]),
            }) + "\n")
        for pairs_subset, score_subset, partition in (
            (validation_pairs, validation_scores, "validation"),
            (group_test_pairs, group_test_scores, "group_test"),
            (temporal_test_pairs, temporal_scores, "temporal_test"),
        ):
            for pair, score in zip(pairs_subset, score_subset, strict=True):
                stream.write(json.dumps({
                    "pair_id": pair["pair_id"],
                    "partition": partition,
                    "score_source": f"seed_{selected_seed}",
                    "cross_encoder_score": float(score),
                }) + "\n")

    metrics = {
        "validation_average_precision": float(
            average_precision_score(
                [pair["label"] for pair in validation_pairs],
                validation_scores,
            )
        ),
        "group_test_average_precision": float(
            average_precision_score(
                [pair["label"] for pair in group_test_pairs],
                group_test_scores,
            )
        ),
        "temporal_test_average_precision": float(
            average_precision_score(
                [pair["label"] for pair in temporal_test_pairs],
                temporal_scores,
            )
        ),
    }
    training_protocol = {
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "early_stopping_patience": patience,
        "max_length": max_length,
        "grouped_oof_folds": n_folds,
        "grouped_oof_exclusion_models": fold_number,
        "grouped_oof_train_pairs_scored": int(len(oof_scores)),
        "grouped_oof_train_pair_coverage": float(len(oof_scores) / len(train_pairs)),
        "device": selected_device,
        "score_output_transform": "sigmoid_single_logit",
    }
    regeneration_seconds = float(time.perf_counter() - run_started)
    if reuse_final_model:
        training_protocol["training_seconds"] = existing_card["training_protocol"].get(
            "training_seconds"
        )
        training_protocol["oof_score_regeneration_seconds"] = regeneration_seconds
    else:
        training_protocol["training_seconds"] = regeneration_seconds

    card = {
        "model_version": f"phase6-cross-encoder-seed-{selected_seed}",
        "base_model": model_name,
        "selected_seed": selected_seed,
        "training_seeds": [int(seed) for seed in seeds],
        "training_seed_validation_average_precision": [
            report["best_validation_average_precision"] for report in seed_reports
        ],
        "training_data_hash": train_data_hash,
        "training_protocol": training_protocol,
        "seed_runs": seed_reports,
        "metrics": metrics,
        "scores_file": str(score_path),
    }
    card_path = destination / "model_card.json"
    card_path.write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    return card
