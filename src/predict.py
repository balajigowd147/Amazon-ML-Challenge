"""Batch inference and submission TSV formatting helpers."""

from __future__ import annotations

import glob
import os
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features import FEATURE_COLS


def load_models(model_dir: str = "models") -> tuple[list[lgb.Booster], float]:
    """Load saved LightGBM fold models and decision threshold."""
    model_paths = sorted(glob.glob(os.path.join(model_dir, "model_fold*.txt")))
    if not model_paths:
        raise FileNotFoundError(f"No model_fold*.txt files found in {model_dir}")

    models = [lgb.Booster(model_file=p) for p in model_paths]

    threshold_path = os.path.join(model_dir, "threshold.pkl")
    if not os.path.exists(threshold_path):
        raise FileNotFoundError(f"Missing threshold file: {threshold_path}")

    with open(threshold_path, "rb") as f:
        threshold = float(pickle.load(f))

    return models, threshold


def predict_candidate_pairs(
    feature_df: pd.DataFrame,
    models: list[lgb.Booster],
    threshold: float,
) -> pd.DataFrame:
    """Score candidate pairs with the LightGBM fold ensemble and apply threshold."""
    if len(feature_df) == 0:
        result = feature_df.copy()
        result["probability"] = pd.Series(dtype=float)
        result["prediction"] = pd.Series(dtype=int)
        return result

    X = feature_df[FEATURE_COLS].values
    probabilities = np.zeros(len(X), dtype=np.float64)
    for model in models:
        probabilities += model.predict(X)
    probabilities /= len(models)

    result = feature_df.copy()
    result["probability"] = probabilities
    result["prediction"] = (probabilities >= threshold).astype(int)
    return result


def build_matching_results(
    prediction_df: pd.DataFrame,
    s1_ids: list[str] | pd.Series,
) -> pd.DataFrame:
    """Format one row per S1 entity for submission (source1_entity_id, matched_entity_ids)."""
    predictions: dict[str, list[str]] = {}

    if len(prediction_df) > 0:
        for s1_id, cand_id, pred in zip(
            prediction_df["s1_id"].tolist(),
            prediction_df["cand_id"].tolist(),
            prediction_df["prediction"].tolist(),
        ):
            if int(pred) != 1:
                continue
            predictions.setdefault(str(s1_id), []).append(str(cand_id))

    rows = []
    seen_s1: set[str] = set()
    for raw_s1_id in s1_ids:
        s1_key = str(raw_s1_id)
        if s1_key in seen_s1:
            continue
        seen_s1.add(s1_key)
        matches = list(dict.fromkeys(predictions.get(s1_key, [])))
        rows.append({
            "source1_entity_id": s1_key,
            "matched_entity_ids": ",".join(matches),
        })

    return pd.DataFrame(rows, columns=["source1_entity_id", "matched_entity_ids"])


def build_candidate_output(
    candidates: dict[str, list[str]],
    s1_ids: list[str] | pd.Series,
) -> pd.DataFrame:
    """Format flattened (source1_entity_id, candidate_entity_id) pairs for submission."""
    rows = []
    for raw_s1_id in s1_ids:
        s1_key = str(raw_s1_id)
        cand_ids = list(dict.fromkeys(map(str, candidates.get(s1_key, []))))
        for cid in cand_ids:
            rows.append({
                "source1_entity_id": s1_key,
                "candidate_entity_id": cid,
            })

    return pd.DataFrame(rows, columns=["source1_entity_id", "candidate_entity_id"])


def validate_submission_tsvs(
    matching_df: pd.DataFrame,
    candidate_df: pd.DataFrame,
    s1_ids: list[str] | pd.Series,
) -> None:
    """Enforce submission invariants: 1 row per S1, unique S1 IDs, matches subset of candidates."""
    expected_ids = [str(x) for x in s1_ids]
    if len(matching_df) != len(expected_ids):
        raise ValueError(
            f"matching_results row count mismatch: expected {len(expected_ids)}, got {len(matching_df)}"
        )

    actual_ids = matching_df["source1_entity_id"].astype(str).tolist()
    if len(set(actual_ids)) != len(expected_ids) or set(actual_ids) != set(expected_ids):
        raise ValueError("Duplicate or missing source1_entity_id in matching_results")

    allowed_by_s1: dict[str, set[str]] = {}
    if len(candidate_df) > 0:
        for s1_id, cand_id in zip(
            candidate_df["source1_entity_id"].astype(str).tolist(),
            candidate_df["candidate_entity_id"].astype(str).tolist(),
        ):
            allowed_by_s1.setdefault(s1_id, set()).add(cand_id)

    for s1_id, matched_str in zip(
        matching_df["source1_entity_id"].astype(str).tolist(),
        matching_df["matched_entity_ids"].fillna("").astype(str).tolist(),
    ):
        if not matched_str:
            continue
        matched_list = [x.strip() for x in matched_str.split(",") if x.strip()]
        if len(matched_list) != len(set(matched_list)):
            raise ValueError(f"Duplicate matched_entity_ids for {s1_id}")
        allowed = allowed_by_s1.get(s1_id, set())
        if not set(matched_list).issubset(allowed):
            raise ValueError(f"Matches for {s1_id} are not a subset of candidate_pairs")
