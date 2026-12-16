"""LightGBM GroupKFold trainer with macro F0.5 threshold tuning."""

from __future__ import annotations

import os
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.evaluate import find_best_threshold
from src.features import FEATURE_COLS


def train_models(
    feature_df: pd.DataFrame,
    n_splits: int = 5,
    all_s1_truth: dict[str, set[str]] | None = None,
    verbose: bool = True,
) -> tuple[list[lgb.Booster], float]:
    """Train GroupKFold LightGBM binary classifiers and tune macro-F0.5 threshold."""
    X = feature_df[FEATURE_COLS].values
    y = feature_df["label"].values
    groups = feature_df["s1_id"].values

    unique_groups = np.unique(groups)
    effective_splits = min(n_splits, len(unique_groups))
    if effective_splits < 2:
        raise ValueError("Need at least 2 distinct S1 groups to run GroupKFold.")

    if verbose:
        print("\n========== TRAINING ==========")
        print(f"Features: {X.shape}")
        print(f"Positive pairs: {int(y.sum()):,}")
        print(f"Negative pairs: {int(len(y) - y.sum()):,}")

    gkf = GroupKFold(n_splits=effective_splits)
    models: list[lgb.Booster] = []
    thresholds: list[float] = []

    params = {
        "objective": "binary",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 20,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "verbosity": -1,
        "seed": 42,
    }

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups), start=1):
        if verbose:
            print(f"\n========== FOLD {fold} ==========")

        X_train, y_train = X[train_idx], y[train_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        positive = max(int(y_train.sum()), 1)
        negative = max(int(len(y_train) - y_train.sum()), 1)
        fold_params = params.copy()
        fold_params["scale_pos_weight"] = negative / positive

        train_data = lgb.Dataset(X_train, label=y_train)
        val_data = lgb.Dataset(X_val, label=y_val)

        model = lgb.train(
            fold_params,
            train_data,
            num_boost_round=500,
            valid_sets=[val_data],
            callbacks=[lgb.early_stopping(50, verbose=verbose)],
        )

        probabilities = model.predict(X_val)
        validation_df = feature_df.iloc[val_idx][["s1_id", "cand_id", "label"]].copy()

        fold_truth = None
        if all_s1_truth is not None:
            val_s1_set = set(map(str, validation_df["s1_id"].unique()))
            fold_truth = {k: v for k, v in all_s1_truth.items() if k in val_s1_set}

        threshold, score = find_best_threshold(
            validation_df,
            probabilities,
            all_s1_truth=fold_truth,
            verbose=verbose,
        )

        if verbose:
            print(f"Fold {fold} F0.5 = {score:.5f}")

        models.append(model)
        thresholds.append(threshold)

    final_threshold = round(float(np.median(thresholds)), 4)
    if verbose:
        print("\n================================")
        print(f"Final threshold: {final_threshold:.3f}")
        print("================================")

    return models, final_threshold


def save_models(
    models: list[lgb.Booster],
    threshold: float,
    model_dir: str = "models",
) -> None:
    """Save LightGBM fold boosters and pickled decision threshold."""
    os.makedirs(model_dir, exist_ok=True)
    for i, model in enumerate(models):
        model.save_model(os.path.join(model_dir, f"model_fold{i}.txt"))

    with open(os.path.join(model_dir, "threshold.pkl"), "wb") as f:
        pickle.dump(float(threshold), f)

    print(f"Saved {len(models)} models to {model_dir}/")


if __name__ == "__main__":
    feature_path = "output/train_features.parquet"
    feature_df = pd.read_parquet(feature_path)
    print(f"Loaded {len(feature_df):,} feature rows")
    models, threshold = train_models(feature_df, n_splits=5)
    save_models(models, threshold, model_dir="models")
