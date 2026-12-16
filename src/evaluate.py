"""Entity-level macro F0.5 metric and probability threshold optimization."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd


def compute_f05(precision: float, recall: float) -> float:
    """Compute F0.5 score weighting precision 4x more than recall."""
    if precision == 0.0 and recall == 0.0:
        return 0.0
    return (1.25 * precision * recall) / (0.25 * precision + recall)


def compute_macro_f05(
    df: pd.DataFrame,
    predictions: np.ndarray | list[int],
    all_s1_truth: dict[str, set[str]] | None = None,
) -> float:
    """Compute macro-averaged F0.5 across S1 entities.

    Singleton protection rules:
    - True singleton with empty prediction -> 1.0
    - True singleton with any false match -> 0.0
    - Non-singleton with empty prediction -> 0.0
    """
    predicted_by_s1: dict[str, set[str]] = defaultdict(set)
    actual_by_s1: dict[str, set[str]] = defaultdict(set)
    seen_s1: set[str] = set()

    s1_ids = [str(x) for x in df["s1_id"].tolist()]
    cand_ids = [str(x) for x in df["cand_id"].tolist()]
    labels = df["label"].tolist()

    for s1_id, cand_id, label, pred in zip(s1_ids, cand_ids, labels, predictions):
        seen_s1.add(s1_id)
        if int(pred) == 1:
            predicted_by_s1[s1_id].add(cand_id)
        if int(label) == 1:
            actual_by_s1[s1_id].add(cand_id)

    if all_s1_truth is not None:
        entity_universe = list(all_s1_truth.keys())
    else:
        entity_universe = list(seen_s1)

    if not entity_universe:
        return 0.0

    scores = []
    for s1_id in entity_universe:
        predicted = predicted_by_s1.get(s1_id, set())
        actual = all_s1_truth[s1_id] if all_s1_truth is not None else actual_by_s1.get(s1_id, set())

        if not actual and not predicted:
            scores.append(1.0)
        elif not actual and predicted:
            scores.append(0.0)
        elif actual and not predicted:
            scores.append(0.0)
        else:
            tp = len(predicted & actual)
            precision = tp / len(predicted)
            recall = tp / len(actual)
            scores.append(compute_f05(precision, recall))

    return float(np.mean(scores))


def compute_singleton_accuracy(
    df: pd.DataFrame,
    predictions: np.ndarray | list[int],
    all_s1_truth: dict[str, set[str]] | None = None,
) -> float:
    """Fraction of true singleton S1 entities that receive zero false matches."""
    predicted_by_s1: dict[str, set[str]] = defaultdict(set)
    actual_by_s1: dict[str, set[str]] = defaultdict(set)
    seen_s1: set[str] = set()

    for s1_id, cand_id, label, pred in zip(
        df["s1_id"].tolist(),
        df["cand_id"].tolist(),
        df["label"].tolist(),
        predictions,
    ):
        s1_key = str(s1_id)
        cand_key = str(cand_id)
        seen_s1.add(s1_key)
        if int(pred) == 1:
            predicted_by_s1[s1_key].add(cand_key)
        if int(label) == 1:
            actual_by_s1[s1_key].add(cand_key)

    entity_universe = list(all_s1_truth.keys()) if all_s1_truth is not None else list(seen_s1)
    singleton_scores = []
    for s1_id in entity_universe:
        actual = all_s1_truth[s1_id] if all_s1_truth is not None else actual_by_s1.get(s1_id, set())
        if not actual:
            singleton_scores.append(1.0 if not predicted_by_s1.get(s1_id) else 0.0)

    if not singleton_scores:
        return 1.0
    return float(np.mean(singleton_scores))


def find_best_threshold(
    df_val: pd.DataFrame,
    probabilities: np.ndarray,
    start: float = 0.30,
    stop: float = 0.96,
    step: float = 0.02,
    all_s1_truth: dict[str, set[str]] | None = None,
    verbose: bool = True,
) -> tuple[float, float]:
    """Grid-search the probability threshold maximizing entity-level macro F0.5."""
    if verbose:
        print("\nSearching for best threshold...")

    thresholds = np.arange(start, stop, step)
    best_threshold = 0.5
    best_score = -1.0

    for threshold in thresholds:
        t = round(float(threshold), 4)
        predictions = (probabilities >= t).astype(int)
        score = compute_macro_f05(df_val, predictions, all_s1_truth=all_s1_truth)

        if verbose:
            print(f"Threshold={t:.2f} F0.5={score:.5f}")

        if score > best_score:
            best_score = score
            best_threshold = t

    if verbose:
        print(f"\nBEST THRESHOLD = {best_threshold:.2f}")
        print(f"BEST VALIDATION F0.5 = {best_score:.5f}")

    return best_threshold, best_score
