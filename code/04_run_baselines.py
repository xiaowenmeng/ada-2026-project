"""Fit distance OLS on training orders and evaluate validation baselines.

OpenAI Codex assisted with implementation.
"""

from pathlib import Path
import hashlib
import json
import os
import platform
import sys
import time

# Fixed for this process before importing numerical libraries.
for variable in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from common.baselines import fit_distance_ols, predict_distance_ols
from common.data_preparation import FEATURE_GROUPS
from common.metrics import evaluate_methods, finalize_predictions


def main():
    started = time.perf_counter()
    source = ROOT / "data/processed/prepared_orders.csv.gz"
    out = ROOT / "results/baselines"
    local_predictions = ROOT / "data/processed/baselines_predictions.csv.gz"
    if out.exists() or local_predictions.exists():
        raise FileExistsError(
            "Existing baseline artifacts retained; no overwrite or automatic rerun."
        )
    with source.open("rb") as f:
        input_hash = hashlib.file_digest(f, "sha256").hexdigest()
    preparation = json.loads(
        (ROOT / "results/preparation_manifest.json").read_text(encoding="utf-8")
    )
    expected = pd.read_csv(ROOT / "results/split_summary.csv").set_index("split")
    checks = []

    def check(name, passed, detail=""):
        checks.append({"check": name, "passed": bool(passed), "detail": detail})
        if not passed:
            raise ValueError(
                f"Baseline stopped: {name}; inspect the mismatch, no new filtering rule applied."
            )

    check(
        "prepared_input_matches_stage3_hash",
        input_hash == preparation["prepared_sha256"],
    )
    check(
        "D_whitelist_matches_frozen_manifest",
        FEATURE_GROUPS["D"] == preparation["feature_groups"]["D"],
    )
    # First pass is split metadata only. Second pass skips ALL test rows before
    # loading actuals/features. No test actuals enter any DataFrame or score.
    split = pd.read_csv(source, usecols=["split"])["split"]
    keep = split.isin(["train", "validation"]).to_numpy()
    columns = [
        "order_id",
        "split",
        "grab_date_local",
        "grab_time",
        "arrive_time",
        "y_minutes",
        "p_minutes",
    ] + FEATURE_GROUPS["D"]
    selected = pd.read_csv(
        source, usecols=columns, skiprows=lambda row: row > 0 and not keep[row - 1]
    )
    check("no_test_rows_loaded", selected.split.isin(["train", "validation"]).all())
    train = selected.loc[selected.split.eq("train")].set_index("order_id")
    validation = selected.loc[selected.split.eq("validation")].set_index("order_id")
    check(
        "training_count_matches_stage3",
        len(train) == int(expected.loc["train", "records"]),
        f"N={len(train)}",
    )
    check(
        "validation_count_matches_stage3",
        len(validation) == int(expected.loc["validation", "records"]),
        f"N={len(validation)}",
    )
    check(
        "unique_disjoint_train_validation_orders",
        train.index.is_unique
        and validation.index.is_unique
        and len(train.index.intersection(validation.index)) == 0,
    )
    check(
        "training_dates_only_17_to_20",
        train.grab_date_local.between("2022-10-17", "2022-10-20").all(),
    )
    check(
        "validation_dates_only_21_to_22",
        validation.grab_date_local.between("2022-10-21", "2022-10-22").all(),
    )
    check(
        "targets_are_minutes",
        np.allclose(
            selected.y_minutes, (selected.arrive_time - selected.grab_time) / 60
        ),
    )
    features = FEATURE_GROUPS["D"]
    train_x, val_x = train[features], validation[features]
    check(
        "exactly_two_distance_predictors",
        list(train_x.columns) == ["courier_to_sender_km", "sender_to_recipient_km"]
        and list(val_x.columns) == features,
    )
    check(
        "target_platform_postevent_fields_not_inputs",
        not set(train_x.columns).intersection(
            {"y_minutes", "p_minutes", "grab_time", "arrive_time", "split"}
        ),
    )

    fit_start = time.perf_counter()
    model = fit_distance_ols(train_x, train.y_minutes)
    fit_seconds = time.perf_counter() - fit_start
    check(
        "OLS_fit_training_rows_only",
        model["fit_rows"] == len(train) and model["fit_split"] == "train",
    )
    raw_prediction = predict_distance_ols(model, val_x)
    final_prediction = finalize_predictions(raw_prediction, "nonnegative")
    check(
        "validation_OLS_predictions_all_finite",
        np.isfinite(raw_prediction.to_numpy()).all(),
    )
    p = validation.p_minutes
    check("platform_has_no_infinite_values", not np.isinf(p.to_numpy()).any())
    common_mask = p.notna()
    coverage_n = int(common_mask.sum())
    coverage_pct = 100 * coverage_n / len(validation)
    check("common_platform_coverage_nonempty", coverage_n > 0)
    predictions = {
        "B1_distance_OLS": raw_prediction,
        "B2_platform_raw": p,
        "B2_platform_nonnegative": p,
    }
    rules = {
        "B1_distance_OLS": "nonnegative",
        "B2_platform_raw": "raw",
        "B2_platform_nonnegative": "nonnegative",
    }
    check(
        "prediction_order_IDs_exactly_aligned",
        all(pred.index.equals(validation.index) for pred in predictions.values()),
    )
    scoring_start = time.perf_counter()
    common_scores = evaluate_methods(
        validation.y_minutes,
        predictions,
        rules=rules,
        sample_name="validation_common_platform_covered",
        common_mask=common_mask,
    )
    common_scores["comparison_scope"] = "common_validation"
    common_scores["negative_final_count"] = [
        int(
            finalize_predictions(predictions[name], rules[name])
            .loc[common_mask]
            .lt(0)
            .sum()
        )
        for name in common_scores.index
    ]
    if coverage_n != len(validation):
        full_ols = evaluate_methods(
            validation.y_minutes,
            {"B1_distance_OLS": raw_prediction},
            rules={"B1_distance_OLS": "nonnegative"},
            sample_name="validation_full_valid_orders",
        )
        full_ols["comparison_scope"] = "full_validation"
        full_ols["negative_final_count"] = int(final_prediction.lt(0).sum())
        scores = pd.concat([common_scores, full_ols])
    else:
        scores = common_scores.copy()
    scoring_seconds = time.perf_counter() - scoring_start
    scores["full_validation_n"] = len(validation)
    scores["platform_valid_n"] = coverage_n
    scores["platform_coverage_pct"] = coverage_pct
    check(
        "all_common_methods_same_sample",
        common_scores.n.nunique() == 1 and common_scores.sample_sha256.nunique() == 1,
    )
    check(
        "no_orders_removed_by_prediction_error",
        len(validation) == int(expected.loc["validation", "records"])
        and len(raw_prediction) == len(validation),
    )
    check("nonnegative_OLS_output", final_prediction.ge(0).all())
    check(
        "imputation_values_from_training_only",
        all(
            np.isclose(model["training_medians_km"][name], train_x[name].median())
            for name in features
        ),
    )
    with source.open("rb") as f:
        check(
            "processed_input_unchanged",
            hashlib.file_digest(f, "sha256").hexdigest() == input_hash,
        )

    # Row-level validation records remain local in the already ignored folder.
    local = pd.DataFrame(
        {
            "split": "validation",
            "y_minutes": validation.y_minutes,
            "ols_raw_minutes": raw_prediction,
            "ols_final_minutes": final_prediction,
            "platform_raw_minutes": p,
            "platform_nonnegative_minutes": finalize_predictions(p, "nonnegative"),
            "in_common_comparison": common_mask,
        }
    )
    local.index.name = "order_id"
    local.to_csv(local_predictions, compression="gzip")
    out.mkdir()
    scores.reset_index().to_csv(
        out / "validation_metrics.csv", index=False, encoding="utf-8-sig"
    )
    coefficient_rows = [
        {"term": "intercept", "value": model["intercept_minutes"], "unit": "minutes"}
    ]
    coefficient_rows += [
        {
            "term": name,
            "value": model["coefficients_minutes_per_km"][name],
            "unit": "minutes_per_km",
        }
        for name in features
    ]
    pd.DataFrame(coefficient_rows).to_csv(
        out / "ols_coefficients.csv", index=False, encoding="utf-8-sig"
    )
    (out / "ols_model.json").write_text(
        json.dumps(model, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    pd.DataFrame(checks).to_csv(out / "checks.csv", index=False, encoding="utf-8-sig")
    run = {
        "stage": 6,
        "source_sha256": input_hash,
        "metrics_source_sha256": hashlib.sha256(
            (ROOT / "code/common/metrics.py").read_bytes()
        ).hexdigest(),
        "features": features,
        "fit_split": "train",
        "fit_rows": len(train),
        "validation_rows": len(validation),
        "common_validation_rows": coverage_n,
        "excluded_from_common": len(validation) - coverage_n,
        "common_exclusion_reason": (
            "none; all validation platform values present"
            if coverage_n == len(validation)
            else "missing recorded platform p only; no error-based filtering"
        ),
        "platform_coverage_pct": coverage_pct,
        "test_targets_loaded": False,
        "test_scored": False,
        "ridge_run": False,
        "lightgbm_run": False,
        "calibration_fit": False,
        "tuning": False,
        "prediction_unit": "minutes",
        "independent_inputs_unit": "km",
        "fixed_numerical_threads": 1,
        "fit_seconds": fit_seconds,
        "scoring_seconds": scoring_seconds,
        "elapsed_seconds": time.perf_counter() - started,
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "os": platform.platform(),
            "cpu": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "solver": "numpy.linalg.lstsq, rcond=None, explicit intercept; no regularization",
        },
        "local_predictions": "data/processed/baselines_predictions.csv.gz",
        "checks_passed": len(checks),
    }
    (out / "run_manifest.json").write_text(
        json.dumps(run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        scores[
            ["n", "mae_minutes", "rmse_minutes", "acc_at_10_pct", "bias_minutes"]
        ].to_string()
    )


if __name__ == "__main__":
    main()
