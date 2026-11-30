"""Minute-based, aligned-order evaluation; no data loading or model fitting.

OpenAI Codex generated these functions for the author's stage-5 metric checks.
"""

import hashlib

import numpy as np
import pandas as pd


def _series(values, name):
    if not isinstance(values, pd.Series):
        raise TypeError(f"{name} must be a Series indexed by order identity.")
    if not values.index.is_unique or values.index.hasnans:
        raise ValueError(f"{name} requires unique, nonmissing order identities.")
    try:
        array = pd.to_numeric(values, errors="raise").to_numpy(
            dtype=float, na_value=np.nan
        )
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"{name} must contain numeric values or explicit missing values."
        ) from exc
    if np.isinf(array).any():
        raise ValueError(
            f"{name} contains infinity; it cannot be masked away or clipped."
        )
    return pd.Series(array, index=values.index, name=values.name)


def finalize_predictions(predictions, rule):
    """Explicit raw/nonnegative rule; NaN stays NaN, infinity always errors."""
    pred = _series(predictions, "predictions")
    if rule == "raw":
        return pred.copy()
    if rule == "nonnegative":
        return pred.clip(lower=0)
    raise ValueError("Prediction rule must be raw or nonnegative.")


def evaluate_methods(actual, predictions, *, rules, sample_name, common_mask=None):
    """Score every method on exactly the same ordered, explicitly named sample.

    Default: missing selected actuals or predictions raise. An optional SINGLE
    common_mask can explicitly select shared coverage; no per-method dropping,
    filling, index intersection, or index reordering is performed.
    """
    y = _series(actual, "actual")
    if not isinstance(sample_name, str) or not sample_name.strip():
        raise ValueError(
            "A nonempty sample_name describing the comparison sample is required."
        )
    if not predictions or set(predictions) != set(rules):
        raise ValueError("Every named method needs an explicit prediction rule.")
    finalized = {}
    numeric_raw = {}
    for name, pred in predictions.items():
        if not isinstance(name, str) or not name:
            raise ValueError("Methods need nonempty string names.")
        raw = _series(pred, name)
        numeric_raw[name] = raw
        if not raw.index.equals(y.index):
            raise ValueError(
                "Method lengths/order identities must match actual exactly; no silent alignment."
            )
        finalized[name] = finalize_predictions(raw, rules[name])
    if common_mask is None:
        mask = pd.Series(True, index=y.index)
    else:
        if (
            not isinstance(common_mask, pd.Series)
            or not common_mask.index.equals(y.index)
            or not pd.api.types.is_bool_dtype(common_mask.dtype)
            or common_mask.isna().any()
        ):
            raise ValueError(
                "common_mask must be one complete, aligned Boolean Series for ALL methods."
            )
        mask = common_mask.astype(bool)
    selected = y.loc[mask]
    if selected.empty:
        raise ValueError("Cannot score an empty comparison sample.")
    if selected.isna().any() or any(
        p.loc[mask].isna().any() for p in finalized.values()
    ):
        raise ValueError(
            "Selected sample contains missing values; never fill with zero or drop by method."
        )
    fingerprint = hashlib.sha256(
        pd.util.hash_pandas_object(selected.index, index=False).to_numpy().tobytes()
    ).hexdigest()
    rows = []
    for name, pred in finalized.items():
        try:
            with np.errstate(over="raise", invalid="raise"):
                error = pred.loc[mask].to_numpy() - selected.to_numpy()
                mae = float(np.mean(np.abs(error)))
                rmse = float(np.sqrt(np.mean(np.square(error))))
                bias = float(np.mean(error))
        except FloatingPointError as exc:
            raise ValueError(
                "Metric arithmetic overflow; check numeric magnitudes."
            ) from exc
        rows.append(
            {
                "method": name,
                "sample_name": sample_name,
                "sample_sha256": fingerprint,
                "n_input": len(y),
                "n": len(selected),
                "n_excluded_common": int((~mask).sum()),
                "prediction_rule": rules[name],
                "mae_minutes": mae,
                "rmse_minutes": rmse,
                "acc_at_10_pct": float(100 * np.mean(np.abs(error) <= 10)),
                "bias_minutes": bias,
                "negative_raw_count": int(numeric_raw[name].loc[mask].lt(0).sum()),
            }
        )
    return pd.DataFrame(rows).set_index("method")


def relative_mae_improvement(scores, *, baseline, candidate):
    """Positive means improvement; compare only rows on the identical sample."""
    if not scores.index.is_unique:
        raise ValueError("Method rows must be unique.")
    reference = scores.loc[baseline]
    comparison = scores.loc[candidate]
    for key in ["sample_name", "sample_sha256", "n"]:
        if reference[key] != comparison[key]:
            raise ValueError(
                "Relative improvement requires the identical named sample and order identities."
            )
    base, new = float(reference.mae_minutes), float(comparison.mae_minutes)
    if not np.isfinite([base, new]).all() or base < 0 or new < 0:
        raise ValueError("MAE values must be finite and nonnegative.")
    delta = base - new
    return {
        "baseline": baseline,
        "candidate": candidate,
        "sample_name": reference.sample_name,
        "sample_sha256": reference.sample_sha256,
        "n": int(reference.n),
        "mae_improvement_minutes": delta,
        "mae_improvement_seconds": 60 * delta,
        "relative_mae_improvement_pct": None if base == 0 else 100 * delta / base,
        "relative_mae_improvement_status": (
            "undefined_zero_baseline" if base == 0 else "defined"
        ),
    }
