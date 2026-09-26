import os
import sys
import pickle

import pandas as pd
import lightgbm as lgb

from data_loader import (
    load_training_data,
    load_test_data
)

from data_cleaner import (
    preprocess_dataframe
)

from blocking import (
    fast_exact_blocking,
    country_filter
)
from features import (
    build_feature_matrix
)

from train import (
    train_models,
    save_models
)

from predict import (
    predict_candidate_pairs,
    build_matching_results,
    build_candidate_output
)


# ============================================================
# CONFIGURATION
# ============================================================

SAMPLE_MODE = True

S1_SAMPLE_SIZE = 10000
S2_SAMPLE_SIZE = 30000
S3_SAMPLE_SIZE = 30000

TFIDF_TOP_K = 30
NGRAM_TOP_K = 20

RANDOM_STATE = 42


# ============================================================
# SAMPLE TRAINING DATA
# ============================================================

def create_training_sample(
    s1,
    s2,
    s3,
    ground_truth
):

    print("\nCreating training sample...")

    # --------------------------------------------------------
    # IMPORTANT:
    # Select S1 first.
    # Then retrieve all S2/S3 records appearing in GT
    # for those S1 entities.
    # --------------------------------------------------------

    s1_sample = s1.sample(
        n=min(
            S1_SAMPLE_SIZE,
            len(s1)
        ),
        random_state=RANDOM_STATE
    ).copy()

    selected_s1_ids = set(
        s1_sample["entity_id"]
    )

    gt_sample = ground_truth[
        ground_truth[
            "source1_entity_id"
        ].isin(selected_s1_ids)
    ].copy()

    # Collect true matched IDs
    true_match_ids = set()

    for value in gt_sample[
        "matched_entity_ids"
    ]:

        if pd.isna(value):
            continue

        value = str(value).strip()

        if not value:
            continue

        for entity_id in value.split(","):

            entity_id = entity_id.strip()

            if entity_id:
                true_match_ids.add(
                    entity_id
                )

    # --------------------------------------------------------
    # Random S2/S3 records + ALL known true matches
    # --------------------------------------------------------

    s2_sample = s2.sample(
        n=min(
            S2_SAMPLE_SIZE,
            len(s2)
        ),
        random_state=RANDOM_STATE
    ).copy()

    s3_sample = s3.sample(
        n=min(
            S3_SAMPLE_SIZE,
            len(s3)
        ),
        random_state=RANDOM_STATE
    ).copy()

    # Add true matches
    s2_true = s2[
        s2["entity_id"].isin(
            true_match_ids
        )
    ]

    s3_true = s3[
        s3["entity_id"].isin(
            true_match_ids
        )
    ]

    s2_sample = pd.concat(
        [s2_sample, s2_true],
        ignore_index=True
    ).drop_duplicates(
        subset=["entity_id"]
    )

    s3_sample = pd.concat(
        [s3_sample, s3_true],
        ignore_index=True
    ).drop_duplicates(
        subset=["entity_id"]
    )

    print(
        f"S1 sample: {len(s1_sample):,}"
    )

    print(
        f"S2 sample: {len(s2_sample):,}"
    )

    print(
        f"S3 sample: {len(s3_sample):,}"
    )

    return (
        s1_sample,
        s2_sample,
        s3_sample
    )


# ============================================================
# GROUND TRUTH DICTIONARY
# ============================================================

def build_labels(
    ground_truth
):

    labels = {}

    for _, row in ground_truth.iterrows():

        s1_id = row[
            "source1_entity_id"
        ]

        value = row[
            "matched_entity_ids"
        ]

        if pd.isna(value):

            labels[s1_id] = []

            continue

        value = str(value).strip()

        if not value:

            labels[s1_id] = []

            continue

        labels[s1_id] = [
            x.strip()
            for x in value.split(",")
            if x.strip()
        ]

    return labels


# ============================================================
# PREPROCESS
# ============================================================

def preprocess_all(
    s1,
    s2,
    s3
):

    print("\n========== PREPROCESSING ==========")

    s1 = preprocess_dataframe(
        s1,
        "Source 1"
    )

    s2 = preprocess_dataframe(
        s2,
        "Source 2"
    )

    s3 = preprocess_dataframe(
        s3,
        "Source 3"
    )

    return s1, s2, s3

# ============================================================
# CREATE CANDIDATES
# ============================================================

def generate_candidates(
    s1,
    s2,
    s3
):

    print("\n========== FAST BLOCKING ==========")

    candidates = fast_exact_blocking(
        s1,
        s2,
        s3
    )

    print(
        "\nApplying country filter..."
    )

    candidates = country_filter(
        s1,
        s2,
        s3,
        candidates
    )

    print(
        "Candidate generation complete."
    )

    return candidates


# ============================================================
# TRAIN
# ============================================================

def run_train():

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    s1, s2, s3, ground_truth = (
        load_training_data()
    )

    # --------------------------------------------------------
    # Sample
    # --------------------------------------------------------

    if SAMPLE_MODE:

        (
            s1,
            s2,
            s3
        ) = create_training_sample(
            s1,
            s2,
            s3,
            ground_truth
        )

        ground_truth = ground_truth[
            ground_truth[
                "source1_entity_id"
            ].isin(
                set(s1["entity_id"])
            )
        ].copy()

    # --------------------------------------------------------
    # Preprocess
    # --------------------------------------------------------

    s1, s2, s3 = preprocess_all(
        s1,
        s2,
        s3
    )
    print("\n========== PREPROCESSING CHECK ==========")

    for label, df in [
    ("S1", s1),
    ("S2", s2),
    ("S3", s3)
    ]:
        print(f"\n{label}:")
        print(f"  Rows: {len(df):,}")
        print(
            f"  Empty name_clean: "
            f"{df['name_clean'].eq('').sum():,}"
        )
        print(
            f"  Empty addr_clean: "
            f"{df['addr_clean'].eq('').sum():,}"
        )
        print(
            f"  Empty country_clean: "
            f"{df['country_clean'].eq('').sum():,}"
        )
        print(
            f"  Example names: "
            f"{df['name_clean'].head(3).tolist()}"
        )

    # --------------------------------------------------------
    # Labels
    # --------------------------------------------------------

    labels = build_labels(
        ground_truth
    )

    # --------------------------------------------------------
    # Candidate generation
    # --------------------------------------------------------

    candidates = generate_candidates(
        s1,
        s2,
        s3
    )

    # --------------------------------------------------------
    # Candidate recall check
    # --------------------------------------------------------

    check_candidate_recall(
        candidates,
        labels
    )

    # --------------------------------------------------------
    # Combine S2 + S3
    # --------------------------------------------------------

    s23 = pd.concat(
        [s2, s3],
        ignore_index=True
    )

    # --------------------------------------------------------
    # Features
    # --------------------------------------------------------

    feature_df = build_feature_matrix(
        s1,
        s23,
        candidates,
        labels
    )

    print(
        "\nFeature matrix:"
    )

    print(
        feature_df.shape
    )

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    models, threshold = train_models(
        feature_df,
        n_splits=5
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    save_models(
        models,
        threshold
    )

    print(
        "\n✅ TRAINING COMPLETE"
    )


# ============================================================
# CANDIDATE RECALL
# ============================================================

def check_candidate_recall(
    candidates,
    labels
):

    total_true = 0
    recovered_true = 0

    for s1_id, true_ids in labels.items():

        true_ids = set(true_ids)

        if not true_ids:
            continue

        candidate_ids = set(
            candidates.get(
                s1_id,
                []
            )
        )

        total_true += len(
            true_ids
        )

        recovered_true += len(
            true_ids
            & candidate_ids
        )

    if total_true == 0:

        print(
            "No true matches found in sample."
        )

        return

    recall = (
        recovered_true
        / total_true
    )

    print(
        "\n========== CANDIDATE RECALL =========="
    )

    print(
        f"True matches: {total_true:,}"
    )

    print(
        f"Recovered: {recovered_true:,}"
    )

    print(
        f"Candidate recall: "
        f"{recall:.4%}"
    )


# ============================================================
# PREDICT
# ============================================================

def run_predict():

    s1, s2, s3 = load_test_data()

    s1, s2, s3 = preprocess_all(
        s1,
        s2,
        s3
    )

    candidates = generate_candidates(
        s1,
        s2,
        s3
    )

    s23 = pd.concat(
        [s2, s3],
        ignore_index=True
    )

    feature_df = build_feature_matrix(
        s1,
        s23,
        candidates
    )

    # --------------------------------------------------------
    # Load models
    # --------------------------------------------------------

    models = []

    fold = 0

    while os.path.exists(
        f"models/model_fold{fold}.txt"
    ):

        models.append(
            lgb.Booster(
                model_file=
                f"models/model_fold{fold}.txt"
            )
        )

        fold += 1

    if not models:

        raise RuntimeError(
            "No trained models found."
        )

    # --------------------------------------------------------
    # Load threshold
    # --------------------------------------------------------

    with open(
        "models/threshold.pkl",
        "rb"
    ) as f:

        threshold = pickle.load(f)

    print(
        f"Loaded {len(models)} models"
    )

    print(
        f"Threshold: {threshold:.3f}"
    )

    # --------------------------------------------------------
    # Predict
    # --------------------------------------------------------

    predictions = predict_candidate_pairs(
        feature_df,
        models,
        threshold
    )

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    os.makedirs(
        "output",
        exist_ok=True
    )

    results = build_matching_results(
        predictions,
        list(s1["entity_id"])
    )

    candidate_output = build_candidate_output(
        candidates,
        list(s1["entity_id"])
    )

    results.to_csv(
        "output/matching_results.tsv",
        sep="\t",
        index=False
    )

    candidate_output.to_csv(
        "output/candidate_pairs.tsv",
        sep="\t",
        index=False
    )

    print(
        "\n✅ Prediction complete."
    )

    print(
        f"Matching results: "
        f"{len(results):,}"
    )

    print(
        f"Candidate output: "
        f"{len(candidate_output):,}"
    )


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    mode = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "train"
    )

    if mode == "train":

        run_train()

    elif mode == "predict":

        run_predict()

    else:

        print(
            "Usage:"
        )

        print(
            "python src/main.py train"
        )

        print(
            "python src/main.py predict"
        )