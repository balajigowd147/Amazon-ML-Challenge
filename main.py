"""Unified CLI entry point for preprocessing, blocking, training, prediction, and demo."""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

from src.blocking_smart import exact_country_blocking, merge_all_blocking
from src.data_cleaner import preprocess_dataframe
from src.evaluate import compute_macro_f05, compute_singleton_accuracy
from src.features import build_feature_matrix
from src.predict import (
    build_candidate_output,
    build_matching_results,
    load_models,
    predict_candidate_pairs,
    validate_submission_tsvs,
)
from src.sparse_blocking import sparse_tfidf_blocking
from src.train import save_models, train_models


PROCESSED_DIR = "processed"
OUTPUT_DIR = "output"
MODEL_DIR = "models"


def create_directories() -> None:
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)


def load_ground_truth_map(gt_path: str) -> dict[str, set[str]]:
    """Parse source1_entity_id -> set(matched_entity_ids) from ground truth TSV."""
    gt_df = pd.read_csv(gt_path, sep="\t", dtype=str).fillna("")
    truth: dict[str, set[str]] = {}
    for s1_id, matched in zip(
        gt_df["source1_entity_id"].tolist(),
        gt_df["matched_entity_ids"].tolist(),
    ):
        s1_key = str(s1_id).strip()
        ids = {x.strip() for x in str(matched).split(",") if x.strip()}
        truth[s1_key] = ids
    return truth


def generate_upgraded_candidates(
    s1: pd.DataFrame,
    s2: pd.DataFrame,
    s3: pd.DataFrame,
    top_k_sparse: int = 25,
    max_cands: int = 60,
) -> dict[str, list[str]]:
    """Run sparse char_wb TF-IDF blocking and merge with multi-strategy smart blockers."""
    s23 = pd.concat([s2, s3], ignore_index=True)
    sparse_cands = sparse_tfidf_blocking(s1, s23, top_k=top_k_sparse)
    return merge_all_blocking(
        s1,
        s23,
        faiss_cands=sparse_cands,
        max_cands=max_cands,
    )


def preprocess_all(
    s1: pd.DataFrame,
    s2: pd.DataFrame,
    s3: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    s1 = preprocess_dataframe(s1, source_label="S1")
    s2 = preprocess_dataframe(s2, source_label="S2")
    s3 = preprocess_dataframe(s3, source_label="S3")
    return s1, s2, s3


def run_preprocess_train(data_dir: str = ".") -> None:
    create_directories()
    s1 = pd.read_csv(os.path.join(data_dir, "train_source1.tsv"), sep="\t")
    s2 = pd.read_csv(os.path.join(data_dir, "train_source2.tsv"), sep="\t")
    s3 = pd.read_csv(os.path.join(data_dir, "train_source3.tsv"), sep="\t")
    s1, s2, s3 = preprocess_all(s1, s2, s3)
    s1.to_parquet(os.path.join(PROCESSED_DIR, "train_s1_processed.parquet"), index=False)
    s2.to_parquet(os.path.join(PROCESSED_DIR, "train_s2_processed.parquet"), index=False)
    s3.to_parquet(os.path.join(PROCESSED_DIR, "train_s3_processed.parquet"), index=False)
    print("Preprocessed training parquets saved to processed/.")


def run_train(
    data_dir: str = ".",
    gt_path: str | None = None,
    model_dir: str = MODEL_DIR,
    output_dir: str = OUTPUT_DIR,
    max_s1: int | None = None,
    max_s23: int | None = None,
    use_processed: bool = False,
) -> dict[str, float]:
    """Run upgraded blocking + feature generation + 5-fold LightGBM training."""
    t0 = time.perf_counter()
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    if gt_path is None:
        gt_path = os.path.join(data_dir, "train_ground_truth.tsv")

    if use_processed and os.path.exists(os.path.join(PROCESSED_DIR, "train_s1_processed.parquet")):
        s1 = pd.read_parquet(os.path.join(PROCESSED_DIR, "train_s1_processed.parquet"))
        s2 = pd.read_parquet(os.path.join(PROCESSED_DIR, "train_s2_processed.parquet"))
        s3 = pd.read_parquet(os.path.join(PROCESSED_DIR, "train_s3_processed.parquet"))
    else:
        s1 = pd.read_csv(os.path.join(data_dir, "train_source1.tsv"), sep="\t")
        s2 = pd.read_csv(os.path.join(data_dir, "train_source2.tsv"), sep="\t")
        s3 = pd.read_csv(os.path.join(data_dir, "train_source3.tsv"), sep="\t")
        s1, s2, s3 = preprocess_all(s1, s2, s3)

    if max_s1 is not None and len(s1) > max_s1:
        s1 = s1.sample(n=max_s1, random_state=42).reset_index(drop=True)

    truth_map = load_ground_truth_map(gt_path)
    s1_ids_set = set(s1["entity_id"].astype(str).tolist())
    truth_map = {k: v for k, v in truth_map.items() if k in s1_ids_set}

    if max_s23 is not None and (len(s2) + len(s3)) > max_s23:
        s23_full = pd.concat([s2, s3], ignore_index=True)
        true_ids = {cid for cids in truth_map.values() for cid in cids}
        true_rows = s23_full[s23_full["entity_id"].astype(str).isin(true_ids)]
        neg_pool = s23_full[~s23_full["entity_id"].astype(str).isin(true_ids)]
        neg_n = max(0, max_s23 - len(true_rows))
        neg_rows = neg_pool.sample(n=min(neg_n, len(neg_pool)), random_state=42)
        s23_sub = pd.concat([true_rows, neg_rows], ignore_index=True)
        s2 = s23_sub[s23_sub["entity_id"].astype(str).str.startswith("S2-")].copy()
        s3 = s23_sub[s23_sub["entity_id"].astype(str).str.startswith("S3-")].copy()

    candidates = generate_upgraded_candidates(s1, s2, s3, top_k_sparse=25, max_cands=60)

    total_gt_pairs = sum(len(v) for v in truth_map.values())
    recovered_pairs = sum(
        len(set(candidates.get(s1_id, [])) & truth_map[s1_id])
        for s1_id in truth_map
    )
    blocking_recall = recovered_pairs / total_gt_pairs if total_gt_pairs else 0.0
    print(f"Blocking Recall: {blocking_recall:.4%} ({recovered_pairs:,}/{total_gt_pairs:,})")

    s23 = pd.concat([s2, s3], ignore_index=True)
    feature_df = build_feature_matrix(s1, s23, candidates, labels=truth_map)
    if len(feature_df) == 0:
        raise RuntimeError("No candidate pairs produced for training.")

    models, threshold = train_models(feature_df, n_splits=5, all_s1_truth=truth_map)
    save_models(models, threshold, model_dir=model_dir)

    pred_df = predict_candidate_pairs(feature_df, models, threshold)
    macro_f05 = compute_macro_f05(pred_df, pred_df["prediction"].values, all_s1_truth=truth_map)
    singleton_acc = compute_singleton_accuracy(pred_df, pred_df["prediction"].values, all_s1_truth=truth_map)

    matching_df = build_matching_results(pred_df, s1["entity_id"].tolist())
    candidate_df = build_candidate_output(candidates, s1["entity_id"].tolist())
    validate_submission_tsvs(matching_df, candidate_df, s1["entity_id"].tolist())

    matching_df.to_csv(os.path.join(output_dir, "matching_results.tsv"), sep="\t", index=False)
    candidate_df.to_csv(os.path.join(output_dir, "candidate_pairs.tsv"), sep="\t", index=False)

    elapsed = time.perf_counter() - t0
    print(f"\nTraining + validation complete in {elapsed:.2f}s:")
    print(f"  Blocking Recall    : {blocking_recall:.4%}")
    print(f"  Macro Entity F0.5  : {macro_f05:.4f}")
    print(f"  Singleton Accuracy : {singleton_acc:.4%}")
    print(f"  Threshold          : {threshold:.4f}")

    return {
        "blocking_recall": blocking_recall,
        "macro_f05": macro_f05,
        "singleton_accuracy": singleton_acc,
        "threshold": threshold,
        "runtime_seconds": elapsed,
    }


def run_predict(
    data_dir: str = ".",
    model_dir: str = MODEL_DIR,
    output_dir: str = OUTPUT_DIR,
    prefix: str = "test",
) -> None:
    """Run upgraded blocking + saved LightGBM ensemble inference and write validated TSVs."""
    os.makedirs(output_dir, exist_ok=True)
    s1 = pd.read_csv(os.path.join(data_dir, f"{prefix}_source1.tsv"), sep="\t")
    s2 = pd.read_csv(os.path.join(data_dir, f"{prefix}_source2.tsv"), sep="\t")
    s3 = pd.read_csv(os.path.join(data_dir, f"{prefix}_source3.tsv"), sep="\t")

    s1, s2, s3 = preprocess_all(s1, s2, s3)
    candidates = generate_upgraded_candidates(s1, s2, s3, top_k_sparse=25, max_cands=60)

    s23 = pd.concat([s2, s3], ignore_index=True)
    feature_df = build_feature_matrix(s1, s23, candidates, labels=None)

    models, threshold = load_models(model_dir=model_dir)
    pred_df = predict_candidate_pairs(feature_df, models, threshold)

    s1_ids = s1["entity_id"].astype(str).tolist()
    matching_df = build_matching_results(pred_df, s1_ids)
    candidate_df = build_candidate_output(candidates, s1_ids)
    validate_submission_tsvs(matching_df, candidate_df, s1_ids)

    matching_path = os.path.join(output_dir, "matching_results.tsv")
    candidate_path = os.path.join(output_dir, "candidate_pairs.tsv")
    matching_df.to_csv(matching_path, sep="\t", index=False)
    candidate_df.to_csv(candidate_path, sep="\t", index=False)
    print(f"Saved validated predictions -> {matching_path}, {candidate_path}")


def run_demo() -> dict[str, float]:
    """Generate synthetic sample_data/ and run fast end-to-end training + validation."""
    from sample_data.generate_sample import generate_synthetic_dataset

    print("\n=== RUNNING SYNTHETIC DEMO PIPELINE (<30s) ===")
    generate_synthetic_dataset(output_dir="sample_data", n_s1=2000, n_s2=2500, n_s3=2500, seed=42)
    return run_train(
        data_dir="sample_data",
        gt_path=os.path.join("sample_data", "train_ground_truth.tsv"),
        model_dir=os.path.join(OUTPUT_DIR, "demo_models"),
        output_dir=os.path.join(OUTPUT_DIR, "demo"),
        use_processed=False,
    )


def run_train_fast() -> None:
    """Baseline fast_exact_blocking candidate generation on preprocessed training data."""
    create_directories()
    s1 = pd.read_parquet(os.path.join(PROCESSED_DIR, "train_s1_processed.parquet"))
    s2 = pd.read_parquet(os.path.join(PROCESSED_DIR, "train_s2_processed.parquet"))
    s3 = pd.read_parquet(os.path.join(PROCESSED_DIR, "train_s3_processed.parquet"))
    candidates = fast_exact_blocking(s1, s2, s3)
    candidates = country_filter(s1, s2, s3, candidates)
    rows = [
        {"source1_entity_id": s1_id, "candidate_entity_id": cid}
        for s1_id, cids in candidates.items()
        for cid in cids
    ]
    out_path = os.path.join(OUTPUT_DIR, "train_candidate_pairs.parquet")
    pd.DataFrame(rows).to_parquet(out_path, index=False)
    print(f"Baseline candidate pairs saved: {len(rows):,} -> {out_path}")


def run_fast() -> None:
    """Baseline fast_exact_blocking test pass."""
    create_directories()
    s1 = pd.read_csv("test_source1.tsv", sep="\t")
    s2 = pd.read_csv("test_source2.tsv", sep="\t")
    s3 = pd.read_csv("test_source3.tsv", sep="\t")
    s1, s2, s3 = preprocess_all(s1, s2, s3)
    candidates = fast_exact_blocking(s1, s2, s3)
    candidates = country_filter(s1, s2, s3, candidates)
    results = pd.DataFrame([
        {"source1_entity_id": str(s1_id), "matched_entity_ids": ",".join(map(str, matched_ids))}
        for s1_id, matched_ids in candidates.items()
    ])
    cand_df = build_candidate_output(candidates, s1["entity_id"].astype(str).tolist())
    results.to_csv(os.path.join(OUTPUT_DIR, "matching_results_test.tsv"), sep="\t", index=False)
    cand_df.to_csv(os.path.join(OUTPUT_DIR, "candidate_pairs_test.tsv"), sep="\t", index=False)
    print(f"Baseline test output saved: {len(results):,} rows")


def main() -> None:
    parser = argparse.ArgumentParser(description="Business Entity Resolution Pipeline")
    parser.add_argument(
        "mode",
        choices=["demo", "preprocess_train", "train", "predict", "train_fast", "fast"],
        help="Pipeline mode to execute",
    )
    parser.add_argument("--data-dir", default=".", help="Directory containing input TSV files")
    parser.add_argument("--gt-path", default=None, help="Path to ground truth TSV for training")
    parser.add_argument("--model-dir", default=MODEL_DIR, help="Directory for saved LightGBM models")
    parser.add_argument("--output-dir", default=OUTPUT_DIR, help="Directory for output TSVs")
    parser.add_argument("--max-s1", type=int, default=None, help="Optional cap on S1 rows for fast runs")
    parser.add_argument("--max-s23", type=int, default=None, help="Optional cap on S2+S3 rows for fast runs")
    parser.add_argument("--use-processed", action="store_true", help="Load from processed/ parquets")
    args = parser.parse_args()

    create_directories()
    if args.mode == "demo":
        run_demo()
    elif args.mode == "preprocess_train":
        run_preprocess_train(data_dir=args.data_dir)
    elif args.mode == "train":
        run_train(
            data_dir=args.data_dir,
            gt_path=args.gt_path,
            model_dir=args.model_dir,
            output_dir=args.output_dir,
            max_s1=args.max_s1,
            max_s23=args.max_s23,
            use_processed=args.use_processed,
        )
    elif args.mode == "predict":
        run_predict(
            data_dir=args.data_dir,
            model_dir=args.model_dir,
            output_dir=args.output_dir,
        )
    elif args.mode == "train_fast":
        run_train_fast()
    elif args.mode == "fast":
        run_fast()


if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv.append("--help")
    main()
