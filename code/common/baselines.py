"""Small distance-only OLS helpers, no regularization or calibration.

OpenAI Codex generated these functions for the author's stage-6 baseline run.
"""

import numpy as np
import pandas as pd

from .data_preparation import FEATURE_GROUPS


def _distance_frame(features):
    if list(features.columns) != FEATURE_GROUPS["D"]:
        raise ValueError("OLS inputs must be exactly the ordered D whitelist.")
    if not features.index.is_unique or features.index.hasnans:
        raise ValueError("OLS requires unique, nonmissing order IDs.")
    numeric = features.apply(pd.to_numeric, errors="raise").astype(float)
    if np.isinf(numeric.to_numpy()).any():
        raise ValueError("Infinite input distance; do not silently impute.")
    return numeric


def fit_distance_ols(train_features, train_actual):
    """Caller passes training only. All fill statistics come from that frame."""
    x = _distance_frame(train_features)
    if not x.index.equals(train_actual.index) or len(x) == 0:
        raise ValueError(
            "Training features and actuals must have identical nonempty ordered IDs."
        )
    y = pd.to_numeric(train_actual, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(y).all():
        raise ValueError("Training target must be finite minutes.")
    medians = x.median()
    if medians.isna().any():
        raise ValueError(
            "All-missing training distance; inspect before choosing another rule."
        )
    design = np.column_stack([np.ones(len(x)), x.fillna(medians).to_numpy()])
    weights, _, rank, singular_values = np.linalg.lstsq(design, y, rcond=None)
    if rank != 3:
        raise ValueError(
            "OLS design is not full rank; inspect rather than silently alter inputs."
        )
    # Mathematical optimality check, not a training performance score.
    normal_residual = design.T @ (design @ weights - y)
    if not np.allclose(normal_residual, 0, atol=1e-5, rtol=0):
        raise ValueError("OLS normal-equation residual check failed.")
    return {
        "method": "B1_distance_OLS",
        "features": list(x.columns),
        "fit_split": "train",
        "fit_rows": len(x),
        "target_unit": "minutes",
        "distance_unit": "km",
        "intercept_minutes": float(weights[0]),
        "coefficients_minutes_per_km": dict(zip(x.columns, map(float, weights[1:]))),
        "imputation": "training column medians only",
        "training_medians_km": medians.to_dict(),
        "training_missing_counts": x.isna().sum().astype(int).to_dict(),
        "design_rank": int(rank),
        "singular_values": singular_values.tolist(),
        "normal_equation_residual_max_abs": float(np.abs(normal_residual).max()),
    }


def predict_distance_ols(model, features):
    x = _distance_frame(features)
    if list(x.columns) != model["features"]:
        raise ValueError("Prediction features differ from fitted OLS inputs.")
    filled = x.fillna(pd.Series(model["training_medians_km"]))
    if not np.isfinite(filled.to_numpy()).all():
        raise ValueError("Unfilled or infinite distance; no sample deletion allowed.")
    coefficients = np.array(
        [model["coefficients_minutes_per_km"][name] for name in x.columns]
    )
    return pd.Series(
        model["intercept_minutes"] + filled.to_numpy() @ coefficients,
        index=x.index,
        name="ols_raw_minutes",
    )
