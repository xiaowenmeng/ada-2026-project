"""Train-only preprocessing and clipped-MAE LightGBM callback for M1--M4.

OpenAI Codex generated this code for the author's fixed stage-7 protocol.
Library API references: LightGBM 3.3.3 train/Parameters documentation (see report).
"""

import numpy as np
import pandas as pd

from .data_preparation import FEATURE_GROUPS
from .metrics import evaluate_methods
from .preprocessing import fit_feature_preprocessor

RIDGE_ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0]
TREE_CANDIDATES = [(15, 100, 1), (31, 100, 1), (15, 300, 5), (31, 300, 5)]


def fit_preprocessor(train_features, group, family):
    if list(train_features.columns) != FEATURE_GROUPS[group]:
        raise ValueError(
            "Preprocessor input differs from the frozen feature whitelist."
        )
    return fit_feature_preprocessor(train_features, family)


def clipped_mae_evaluator(actual, expected_dataset):
    """Use full-precision captured actuals and the already verified metric code.

    Dataset stores labels with native precision, so do not silently substitute
    get_label() for the original minute target used in final scoring.
    """
    captured = actual.copy()

    def evaluate(raw_prediction, dataset):
        if dataset is not expected_dataset or len(raw_prediction) != len(captured):
            raise ValueError(
                "Early-stopping dataset or order count is not the fixed validation set."
            )
        pred = pd.Series(np.asarray(raw_prediction, dtype=float), index=captured.index)
        scores = evaluate_methods(
            captured,
            {"early_stop": pred},
            rules={"early_stop": "nonnegative"},
            sample_name="validation_full_valid_orders",
        )
        return "mae_nonnegative", float(scores.loc["early_stop", "mae_minutes"]), False

    return evaluate


def candidate_key(row):
    if row["family"] == "Ridge":
        return (row["mae_minutes"], -row["alpha"])
    return (
        row["mae_minutes"],
        row["num_leaves"],
        -row["min_child_samples"],
        -row["reg_lambda"],
    )
