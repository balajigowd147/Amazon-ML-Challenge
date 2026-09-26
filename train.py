import os
import pickle

import numpy as np
import lightgbm as lgb

from sklearn.model_selection import GroupKFold

from features import FEATURE_COLS
from evaluate import find_best_threshold


def train_models(
    feature_df,
    n_splits=5
):

    X = feature_df[
        FEATURE_COLS
    ].values

    y = feature_df[
        "label"
    ].values

    groups = feature_df[
        "s1_id"
    ].values

    print("\n========== TRAINING ==========")

    print(
        f"Features: {X.shape}"
    )

    print(
        f"Positive pairs: {y.sum():,}"
    )

    print(
        f"Negative pairs: "
        f"{len(y) - y.sum():,}"
    )

    gkf = GroupKFold(
        n_splits=n_splits
    )

    models = []
    thresholds = []

    params = {

        "objective": "binary",

        "learning_rate": 0.05,

        "num_leaves": 63,

        "min_child_samples": 20,

        "feature_fraction": 0.8,

        "bagging_fraction": 0.8,

        "bagging_freq": 5,

        "verbosity": -1,

        "seed": 42
    }

    for fold, (
        train_idx,
        val_idx
    ) in enumerate(
        gkf.split(
            X,
            y,
            groups
        ),
        start=1
    ):

        print(
            f"\n========== FOLD {fold} =========="
        )

        X_train = X[
            train_idx
        ]

        y_train = y[
            train_idx
        ]

        X_val = X[
            val_idx
        ]

        y_val = y[
            val_idx
        ]

        # ----------------------------------------------------
        # Handle class imbalance automatically
        # ----------------------------------------------------

        positive = max(
            y_train.sum(),
            1
        )

        negative = (
            len(y_train)
            - y_train.sum()
        )

        scale_pos_weight = (
            negative / positive
        )

        fold_params = params.copy()

        fold_params[
            "scale_pos_weight"
        ] = scale_pos_weight

        train_data = lgb.Dataset(
            X_train,
            label=y_train
        )

        val_data = lgb.Dataset(
            X_val,
            label=y_val
        )

        model = lgb.train(

            fold_params,

            train_data,

            num_boost_round=500,

            valid_sets=[
                val_data
            ],

            callbacks=[
                lgb.early_stopping(
                    50,
                    verbose=True
                )
            ]
        )

        # ----------------------------------------------------
        # Validation predictions
        # ----------------------------------------------------

        probabilities = model.predict(
            X_val
        )

        validation_df = feature_df.iloc[
            val_idx
        ][
            [
                "s1_id",
                "cand_id",
                "label"
            ]
        ].copy()

        threshold, score = (
            find_best_threshold(
                validation_df,
                probabilities
            )
        )

        print(
            f"Fold {fold} F0.5 = "
            f"{score:.5f}"
        )

        models.append(model)

        thresholds.append(
            threshold
        )

    final_threshold = float(
        np.median(thresholds)
    )

    print(
        "\n================================"
    )

    print(
        f"Final threshold: "
        f"{final_threshold:.3f}"
    )

    print(
        "================================"
    )

    return models, final_threshold


def save_models(
    models,
    threshold,
    model_dir="models"
):

    os.makedirs(
        model_dir,
        exist_ok=True
    )

    for i, model in enumerate(models):

        model.save_model(
            f"{model_dir}/model_fold{i}.txt"
        )

    with open(
        f"{model_dir}/threshold.pkl",
        "wb"
    ) as f:

        pickle.dump(
            threshold,
            f
        )

    print(
        f"Saved {len(models)} models"
    )