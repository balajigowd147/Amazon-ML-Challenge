"""Unit tests for macro-F0.5, singleton protection, submission TSVs, and FastAPI."""

from __future__ import annotations

import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import api
from src.evaluate import compute_f05, compute_macro_f05, compute_singleton_accuracy, find_best_threshold
from src.features import FEATURE_COLS
from src.predict import build_candidate_output, build_matching_results, validate_submission_tsvs


def test_macro_f05_and_singleton_protection():
    assert compute_f05(0.0, 0.0) == 0.0
    assert compute_f05(1.0, 1.0) == pytest.approx(1.0)
    # F0.5 weights precision higher than recall.
    assert compute_f05(0.9, 0.5) > compute_f05(0.5, 0.9)

    df = pd.DataFrame([
        {"s1_id": "S1-1", "cand_id": "S2-1", "label": 0},  # True singleton
        {"s1_id": "S1-2", "cand_id": "S2-2", "label": 1},  # True match
    ])
    # S1-1 predicted empty (1.0), S1-2 predicted match (1.0) -> 1.0
    assert compute_macro_f05(df, [0, 1]) == pytest.approx(1.0)
    assert compute_singleton_accuracy(df, [0, 1]) == pytest.approx(1.0)

    # False positive on singleton S1-1 -> 0.0 for S1-1, 1.0 for S1-2 -> 0.5
    assert compute_macro_f05(df, [1, 1]) == pytest.approx(0.5)
    assert compute_singleton_accuracy(df, [1, 1]) == pytest.approx(0.0)


def test_find_best_threshold_protects_singletons():
    df = pd.DataFrame([
        {"s1_id": "S1-1", "cand_id": "S2-1", "label": 0},
        {"s1_id": "S1-2", "cand_id": "S2-2", "label": 1},
    ])
    probs = np.array([0.45, 0.85])
    thr, score = find_best_threshold(df, probs, verbose=False)
    assert 0.46 <= thr <= 0.85
    assert score == pytest.approx(1.0)


def test_submission_tsv_rules_and_validation():
    s1_ids = ["S1-1", "S1-2", "S1-3"]
    candidates = {
        "S1-1": ["S2-1", "S3-1"],
        "S1-2": ["S2-2"],
        "S1-3": [],
    }
    pred_df = pd.DataFrame([
        {"s1_id": "S1-1", "cand_id": "S2-1", "prediction": 1},
        {"s1_id": "S1-1", "cand_id": "S3-1", "prediction": 0},
        {"s1_id": "S1-2", "cand_id": "S2-2", "prediction": 0},
    ])

    matching_df = build_matching_results(pred_df, s1_ids)
    candidate_df = build_candidate_output(candidates, s1_ids)

    assert list(matching_df.columns) == ["source1_entity_id", "matched_entity_ids"]
    assert list(candidate_df.columns) == ["source1_entity_id", "candidate_entity_id"]
    assert len(matching_df) == 3
    assert matching_df.loc[matching_df["source1_entity_id"] == "S1-3", "matched_entity_ids"].iloc[0] == ""
    validate_submission_tsvs(matching_df, candidate_df, s1_ids)

    # Matching an entity outside candidate_pairs must raise ValueError
    bad_matching = matching_df.copy()
    bad_matching.loc[0, "matched_entity_ids"] = "S2-NONEXISTENT"
    with pytest.raises(ValueError):
        validate_submission_tsvs(bad_matching, candidate_df, s1_ids)


def test_fastapi_health_and_predict(tmp_path, monkeypatch):
    # Train a tiny deterministic LightGBM model in tmp_path so API tests never depend on external artifacts.
    rng = np.random.default_rng(42)
    X = rng.uniform(0.0, 1.0, size=(60, len(FEATURE_COLS)))
    y = (X[:, 0] > 0.5).astype(int)
    booster = lgb.train(
        {"objective": "binary", "verbosity": -1, "min_data_in_leaf": 2},
        lgb.Dataset(X, label=y),
        num_boost_round=5,
    )
    booster.save_model(str(tmp_path / "model_fold0.txt"))
    with open(tmp_path / "threshold.pkl", "wb") as f:
        pickle.dump(0.5, f)

    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    api._STATE.update({"models": None, "threshold": None, "model_dir": None})

    with TestClient(api.app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_json = health_resp.json()
        assert health_json["status"] == "ok"
        assert health_json["n_models"] == 1

        pred_resp = client.post(
            "/predict",
            json={
                "source1": {
                    "entity_id": "S1-100",
                    "business_name": "Apex Logistics Pvt Ltd",
                    "business_address": "10 MG Rd, Bengaluru 560001",
                    "country": "India",
                },
                "candidates": [
                    {
                        "entity_id": "S2-200",
                        "business_name": "Apex Logistics Private Limited",
                        "business_address": "10 MG Road, Bengaluru 560001",
                        "country": "India",
                    }
                ],
            },
        )
        assert pred_resp.status_code == 200
        body = pred_resp.json()
        assert body["source1_entity_id"] == "S1-100"
        assert len(body["predictions"]) == 1
        assert 0.0 <= body["predictions"][0]["probability"] <= 1.0
