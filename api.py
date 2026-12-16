"""FastAPI serving endpoint for Business Entity Resolution."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.data_cleaner import preprocess_dataframe
from src.features import FEATURE_COLS, compute_pair_features
from src.predict import load_models


class EntityRecord(BaseModel):
    entity_id: str = Field(..., description="Unique entity identifier")
    business_name: str = Field(..., description="Raw business name")
    business_address: str = Field(default="", description="Raw business address")
    country: str = Field(default="", description="Country code or name")


class PredictRequest(BaseModel):
    source1: EntityRecord
    candidates: list[EntityRecord] = Field(default_factory=list)


class CandidateScore(BaseModel):
    candidate_entity_id: str
    probability: float
    is_match: bool


class PredictResponse(BaseModel):
    source1_entity_id: str
    threshold: float
    matched_entity_ids: list[str]
    predictions: list[CandidateScore]


_STATE: dict[str, Any] = {
    "models": None,
    "threshold": None,
    "model_dir": None,
}


def _resolve_model_dir() -> str:
    env_dir = os.getenv("MODEL_DIR")
    if env_dir:
        return env_dir
    if os.path.exists(os.path.join("models", "model_fold0.txt")):
        return "models"
    if os.path.exists(os.path.join("output", "demo_models", "model_fold0.txt")):
        return os.path.join("output", "demo_models")
    return "models"


def ensure_models_loaded() -> tuple[list[Any], float, str]:
    if _STATE["models"] is None or _STATE["threshold"] is None:
        model_dir = _resolve_model_dir()
        models, threshold = load_models(model_dir=model_dir)
        _STATE["models"] = models
        _STATE["threshold"] = threshold
        _STATE["model_dir"] = model_dir
    return _STATE["models"], float(_STATE["threshold"]), str(_STATE["model_dir"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        ensure_models_loaded()
    except FileNotFoundError:
        pass
    yield


app = FastAPI(
    title="Business Entity Resolution API",
    version="1.0.0",
    description="Multi-source business entity matching using LightGBM fold ensemble.",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, Any]:
    try:
        models, threshold, model_dir = ensure_models_loaded()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "status": "ok",
        "n_models": len(models),
        "threshold": threshold,
        "model_dir": model_dir,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    try:
        models, threshold, _ = ensure_models_loaded()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if not payload.candidates:
        return PredictResponse(
            source1_entity_id=payload.source1.entity_id,
            threshold=threshold,
            matched_entity_ids=[],
            predictions=[],
        )

    s1_raw = pd.DataFrame([payload.source1.model_dump()])
    cand_raw = pd.DataFrame([c.model_dump() for c in payload.candidates])

    s1_clean = preprocess_dataframe(s1_raw, source_label="API-S1").iloc[0].to_dict()
    cand_clean = preprocess_dataframe(cand_raw, source_label="API-CAND")

    feature_rows = []
    cand_ids = []
    for cand_row in cand_clean.to_dict(orient="records"):
        feats = compute_pair_features(s1_clean, cand_row)
        feature_rows.append([float(feats[col]) for col in FEATURE_COLS])
        cand_ids.append(str(cand_row["entity_id"]))

    X = np.asarray(feature_rows, dtype=np.float32)
    probs = np.zeros(len(X), dtype=np.float64)
    for model in models:
        probs += model.predict(X)
    probs /= len(models)

    predictions = []
    matched_ids = []
    for cid, prob in zip(cand_ids, probs.tolist()):
        is_match = prob >= threshold
        if is_match:
            matched_ids.append(cid)
        predictions.append(
            CandidateScore(
                candidate_entity_id=cid,
                probability=round(float(prob), 6),
                is_match=is_match,
            )
        )

    return PredictResponse(
        source1_entity_id=payload.source1.entity_id,
        threshold=threshold,
        matched_entity_ids=matched_ids,
        predictions=predictions,
    )
