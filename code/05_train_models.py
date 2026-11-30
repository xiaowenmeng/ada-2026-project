"""Select Ridge and LightGBM configurations using validation MAE.

OpenAI Codex assisted with implementation.
"""

from pathlib import Path
import json
import os
import pickle
import platform
import sys
import time
import traceback

for variable in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[variable] = "1"

import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil
import sklearn
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from common.io import file_digest as digest
from common.baselines import predict_distance_ols
from common.data_preparation import FEATURE_GROUPS
from common.metrics import (
    evaluate_methods,
    finalize_predictions,
    relative_mae_improvement,
)
from common.model_selection import (
    RIDGE_ALPHAS,
    TREE_CANDIDATES,
    candidate_key,
    clipped_mae_evaluator,
    fit_preprocessor,
)


def main():
    started = time.perf_counter()
    np.random.seed(42)
    process = psutil.Process()
    # Serialize native tree models through Python UTF-8 I/O for portable paths.
    out = ROOT / "results/model_selection"
    local = ROOT / "data/processed/model_selection"
    if out.exists() or local.exists():
        raise FileExistsError(
            "Model-selection outputs already exist; retained without overwrite."
        )
    metric_hash = digest(ROOT / "code/common/metrics.py")
    sentinel = object()
    synthetic_eval = clipped_mae_evaluator(
        pd.Series([5.0, 10.0], index=["a", "b"]), sentinel
    )
    callback_result = synthetic_eval(np.array([-10.0, 20.0]), sentinel)
    if callback_result != ("mae_nonnegative", 7.5, False):
        raise ValueError("Synthetic clipped early-stopping callback check failed.")
    out.mkdir()
    local.mkdir()
    checks = []

    def check(name, passed, detail=""):
        checks.append({"check": name, "passed": bool(passed), "detail": detail})
        pd.DataFrame(checks).to_csv(
            out / "checks.csv", index=False, encoding="utf-8-sig"
        )
        if not passed:
            raise ValueError(
                f"Model selection stopped: {name}; no rule or budget change made."
            )

    check(
        "synthetic_early_stop_clipped_MAE",
        callback_result == ("mae_nonnegative", 7.5, False),
    )
    source = ROOT / "data/processed/prepared_orders.csv.gz"
    source_hash = digest(source)
    preparation = json.loads(
        (ROOT / "results/preparation_manifest.json").read_text(encoding="utf-8")
    )
    check("prepared_hash_frozen", source_hash == preparation["prepared_sha256"])
    check(
        "whitelists_frozen",
        all(
            FEATURE_GROUPS[group] == preparation["feature_groups"][group]
            for group in ["D", "C"]
        ),
    )
    # Membership-only pass first; no test target row is loaded in the second pass.
    membership = (
        pd.read_csv(source, usecols=["split"])["split"]
        .isin(["train", "validation"])
        .to_numpy()
    )
    columns = ["order_id", "split", "y_minutes", "p_minutes"] + FEATURE_GROUPS["C"]
    data = pd.read_csv(
        source,
        usecols=columns,
        skiprows=lambda row: row > 0 and not membership[row - 1],
        dtype={"area_id": str},
    )
    train = data.loc[data.split.eq("train")].set_index("order_id")
    validation = data.loc[data.split.eq("validation")].set_index("order_id")
    expected = pd.read_csv(ROOT / "results/split_summary.csv").set_index("split")
    check("no_test_rows_loaded", data.split.isin(["train", "validation"]).all())
    check(
        "fixed_train_validation_counts",
        len(train) == expected.loc["train", "records"]
        and len(validation) == expected.loc["validation", "records"],
        f"train={len(train)}; validation={len(validation)}",
    )
    check(
        "unique_disjoint_order_IDs",
        train.index.is_unique
        and validation.index.is_unique
        and len(train.index.intersection(validation.index)) == 0,
    )
    check(
        "actual_targets_finite",
        np.isfinite(train.y_minutes).all() and np.isfinite(validation.y_minutes).all(),
    )
    base_params = {
        "objective": "regression",
        "metric": "None",
        "learning_rate": 0.05,
        "num_threads": 1,
        "seed": 42,
        "data_random_seed": 42,
        "feature_fraction_seed": 42,
        "bagging_seed": 42,
        "deterministic": True,
        "force_col_wise": True,
        "feature_pre_filter": False,
        "feature_fraction": 1.0,
        "bagging_fraction": 1.0,
        "bagging_freq": 0,
        "verbosity": -1,
    }
    # A small TRAINING-ONLY resource check using a planned configuration, not an
    # extra validation candidate, search setting or model-choice result.
    probe_start = time.perf_counter()
    probe_x = train[FEATURE_GROUPS["D"]].iloc[:4096].to_numpy()
    rss_before = process.memory_info().rss
    probe_model = lgb.train(
        {**base_params, "num_leaves": 15, "min_data_in_leaf": 100, "lambda_l2": 1},
        lgb.Dataset(probe_x, label=train.y_minutes.iloc[:4096]),
        num_boost_round=5,
    )
    probe = {
        "purpose": "training-only time/memory check, no validation or selection",
        "rows": len(probe_x),
        "rounds": 5,
        "params": {
            **base_params,
            "num_leaves": 15,
            "min_data_in_leaf": 100,
            "lambda_l2": 1,
        },
        "elapsed_seconds": time.perf_counter() - probe_start,
        "rss_before_mib": rss_before / 2**20,
        "rss_after_mib": process.memory_info().rss / 2**20,
        "budget_changed": False,
    }
    (out / "resource_probe.json").write_text(
        json.dumps(probe, indent=2) + "\n", encoding="utf-8"
    )
    del probe_model
    print(
        f'Training-only resource check done: {probe["elapsed_seconds"]:.3f}s; no validation scored.',
        flush=True,
    )
    rows, learning_curves, selected_rows, selected_raw, preprocess_records = (
        [],
        [],
        {},
        {},
        [],
    )
    for method, family, group in [
        ("M1", "Ridge", "D"),
        ("M2", "LightGBM", "D"),
        ("M3", "Ridge", "C"),
        ("M4", "LightGBM", "C"),
    ]:
        feature_names = FEATURE_GROUPS[group]
        check(
            f"{method}_exact_whitelist",
            list(train[feature_names].columns) == feature_names
            and not set(feature_names).intersection(
                {"y_minutes", "p_minutes", "arrive_time", "fetch_time"}
            ),
        )
        prep_start = time.perf_counter()
        preprocessor, x_train = fit_preprocessor(train[feature_names], group, family)
        x_val = np.asarray(
            preprocessor.transform(validation[feature_names]), dtype=float
        )
        prep_seconds = time.perf_counter() - prep_start
        check(
            f"{method}_transformed_inputs_finite",
            np.isfinite(x_train).all() and np.isfinite(x_val).all(),
        )
        numeric_cols = [col for col in feature_names if col != "area_id"]
        fitted_numeric = preprocessor.named_transformers_["numeric"]
        check(
            f"{method}_imputer_train_only",
            np.allclose(
                fitted_numeric.named_steps["impute"].statistics_,
                train[numeric_cols].median(),
            ),
        )
        if family == "Ridge":
            check(
                f"{method}_scaler_train_only",
                fitted_numeric.named_steps["scale"].n_samples_seen_ == len(train),
            )
        categories = []
        if group == "C":
            categories = (
                preprocessor.named_transformers_["area"]
                .named_steps["onehot"]
                .categories_[0]
                .tolist()
            )
            check(
                f"{method}_onehot_train_only",
                set(categories) == set(train.area_id.unique()),
            )
        prep_record = {
            "method": method,
            "family": family,
            "group": group,
            "fit_rows": len(train),
            "raw_features": feature_names,
            "transformed_features": preprocessor.get_feature_names_out().tolist(),
            "training_imputer_medians": fitted_numeric.named_steps[
                "impute"
            ].statistics_.tolist(),
            "numeric_standardized": family == "Ridge",
            "training_area_categories": categories,
            "validation_unknown_area_count": (
                int((~validation.area_id.isin(categories)).sum()) if group == "C" else 0
            ),
            "preprocess_seconds": prep_seconds,
        }
        if family == "Ridge":
            scaler = fitted_numeric.named_steps["scale"]
            prep_record.update(
                {
                    "scaler_mean": scaler.mean_.tolist(),
                    "scaler_scale": scaler.scale_.tolist(),
                }
            )
        preprocess_records.append(prep_record)
        with (local / f"{method}_preprocessor.pkl").open("wb") as f:
            pickle.dump(preprocessor, f)
        grid = (
            [{"alpha": alpha} for alpha in RIDGE_ALPHAS]
            if family == "Ridge"
            else [
                {
                    "num_leaves": leaves,
                    "min_child_samples": child,
                    "reg_lambda": penalty,
                }
                for leaves, child, penalty in TREE_CANDIDATES
            ]
        )
        for number, candidate in enumerate(grid, 1):
            candidate_id = f"{method}_{number}"
            row = {
                "method": method,
                "candidate_id": candidate_id,
                "family": family,
                "group": group,
                **candidate,
                "seed": 42,
                "threads": 1,
                "fit_rows": len(train),
                "validation_rows": len(validation),
                "status": "running",
                "error_type": "",
                "error_message": "",
                "best_iteration": None,
                "evaluated_iterations": None,
                "preprocess_seconds_once_per_method": prep_seconds,
            }
            candidate_start = time.perf_counter()
            try:
                fit_start = time.perf_counter()
                if family == "Ridge":
                    estimator = Ridge(
                        alpha=candidate["alpha"],
                        fit_intercept=True,
                        solver="cholesky",
                        random_state=42,
                    )
                    estimator.fit(x_train, train.y_minutes.to_numpy())
                    fitted_params = estimator.get_params(deep=False)
                    row["fit_seconds"] = time.perf_counter() - fit_start
                    raw = pd.Series(estimator.predict(x_val), index=validation.index)
                else:
                    params = {
                        **base_params,
                        "num_leaves": candidate["num_leaves"],
                        "min_data_in_leaf": candidate["min_child_samples"],
                        "lambda_l2": candidate["reg_lambda"],
                    }
                    train_dataset = lgb.Dataset(
                        x_train,
                        label=train.y_minutes.to_numpy(),
                        feature_name=prep_record["transformed_features"],
                        params=params,
                    )
                    val_dataset = lgb.Dataset(
                        x_val,
                        label=validation.y_minutes.to_numpy(),
                        reference=train_dataset,
                    )
                    history = {}
                    evaluator = clipped_mae_evaluator(validation.y_minutes, val_dataset)
                    estimator = lgb.train(
                        params,
                        train_dataset,
                        num_boost_round=600,
                        valid_sets=[val_dataset],
                        valid_names=["validation"],
                        feval=evaluator,
                        callbacks=[
                            lgb.record_evaluation(history),
                            lgb.early_stopping(
                                50, first_metric_only=True, verbose=False
                            ),
                        ],
                    )
                    row["fit_seconds"] = time.perf_counter() - fit_start
                    check(
                        f"{candidate_id}_only_custom_metric_monitored",
                        list(history) == ["validation"]
                        and list(history["validation"]) == ["mae_nonnegative"],
                    )
                    curve = history["validation"]["mae_nonnegative"]
                    best = int(estimator.best_iteration)
                    check(
                        f"{candidate_id}_best_iteration_is_first_minimum",
                        best == int(np.argmin(curve)) + 1,
                    )
                    raw = pd.Series(
                        estimator.predict(x_val, num_iteration=best, num_threads=1),
                        index=validation.index,
                    )
                    row.update(
                        {"best_iteration": best, "evaluated_iterations": len(curve)}
                    )
                    fitted_params = params
                    for iteration, value in enumerate(curve, 1):
                        learning_curves.append(
                            {
                                "candidate_id": candidate_id,
                                "method": method,
                                "iteration": iteration,
                                "validation_mae_nonnegative_minutes": value,
                            }
                        )
                score_start = time.perf_counter()
                scores = evaluate_methods(
                    validation.y_minutes,
                    {method: raw},
                    rules={method: "nonnegative"},
                    sample_name="validation_full_valid_orders",
                )
                score = scores.loc[method]
                for name in [
                    "n",
                    "mae_minutes",
                    "rmse_minutes",
                    "acc_at_10_pct",
                    "bias_minutes",
                    "negative_raw_count",
                ]:
                    row[name] = (
                        float(score[name])
                        if name not in ["n", "negative_raw_count"]
                        else int(score[name])
                    )
                if family == "LightGBM":
                    check(
                        f"{candidate_id}_early_stop_and_final_MAE_agree",
                        np.isclose(
                            row["mae_minutes"], curve[best - 1], atol=1e-10, rtol=0
                        ),
                    )
                row.update(
                    {
                        "score_seconds": time.perf_counter() - score_start,
                        "status": "success",
                        "parameters_json": json.dumps(fitted_params, sort_keys=True),
                        "elapsed_seconds": time.perf_counter() - candidate_start,
                    }
                )
                if method not in selected_rows or candidate_key(row) < candidate_key(
                    selected_rows[method]
                ):
                    selected_rows[method] = dict(row)
                    selected_raw[method] = raw.copy()
                    if family == "LightGBM":
                        model_text = estimator.model_to_string(
                            num_iteration=int(row["best_iteration"])
                        )
                        (local / f"{method}_model.txt").write_text(
                            model_text, encoding="utf-8"
                        )
                        restored = lgb.Booster(model_str=model_text)
                        check(
                            f"{candidate_id}_UTF8_model_roundtrip",
                            np.allclose(
                                restored.predict(x_val[:32], num_threads=1),
                                raw.iloc[:32],
                                atol=1e-12,
                                rtol=0,
                            ),
                        )
                    else:
                        with (local / f"{method}_model.pkl").open("wb") as f:
                            pickle.dump(estimator, f)
                print(
                    f'{candidate_id}: MAE={row["mae_minutes"]:.6f}, best_iteration={row["best_iteration"]}, elapsed={row["elapsed_seconds"]:.2f}s',
                    flush=True,
                )
            except Exception as exc:
                row.update(
                    {
                        "status": "failed",
                        "error_type": type(exc).__name__,
                        "error_message": str(exc).split("\n")[0][:300],
                        "elapsed_seconds": time.perf_counter() - candidate_start,
                    }
                )
                (local / f"{candidate_id}_failure.txt").write_text(
                    traceback.format_exc(), encoding="utf-8"
                )
                print(
                    f"{candidate_id}: FAILED {type(exc).__name__}; recorded without changing search.",
                    flush=True,
                )
            rows.append(row)
            pd.DataFrame(rows).to_csv(
                out / "candidate_validation.csv", index=False, encoding="utf-8-sig"
            )
            pd.DataFrame(learning_curves).to_csv(
                out / "lightgbm_learning_curves.csv", index=False, encoding="utf-8-sig"
            )
        del x_train, x_val, preprocessor

    check(
        "all_18_planned_candidates_succeeded",
        len(rows) == 18 and all(row["status"] == "success" for row in rows),
        "Failures remain explicit in candidate_validation.csv; final comparisons require all planned candidates to succeed.",
    )
    check("selected_only_M1_to_M4", set(selected_rows) == {"M1", "M2", "M3", "M4"})
    (out / "selected_configs.json").write_text(
        json.dumps(selected_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out / "preprocessing.json").write_text(
        json.dumps(preprocess_records, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    # Use the OLS model produced by the baseline stage without refitting it.
    ols_model = json.loads(
        (ROOT / "results/baselines/ols_model.json").read_text(encoding="utf-8")
    )
    ols_raw = predict_distance_ols(ols_model, validation[FEATURE_GROUPS["D"]])
    predictions = {
        "B1_distance_OLS": ols_raw,
        "B2_platform_raw": validation.p_minutes,
        "B2_platform_nonnegative": validation.p_minutes,
        **selected_raw,
    }
    rules = {
        name: ("raw" if name == "B2_platform_raw" else "nonnegative")
        for name in predictions
    }
    common_mask = validation.p_minutes.notna()
    table = evaluate_methods(
        validation.y_minutes,
        predictions,
        rules=rules,
        sample_name="validation_common_platform_covered",
        common_mask=common_mask,
    )
    table["negative_final_count"] = [
        int(
            finalize_predictions(predictions[name], rules[name])
            .loc[common_mask]
            .lt(0)
            .sum()
        )
        for name in table.index
    ]
    table["platform_coverage_pct"] = 100 * common_mask.mean()
    table.to_csv(out / "validation_comparison.csv", encoding="utf-8-sig")
    old = pd.read_csv(ROOT / "results/baselines/validation_metrics.csv").set_index(
        "method"
    )
    cols = ["mae_minutes", "rmse_minutes", "acc_at_10_pct", "bias_minutes"]
    check(
        "fixed_baseline_results_reproduced",
        np.allclose(table.loc[old.index, cols], old[cols], atol=1e-10, rtol=0),
    )
    check(
        "all_methods_identical_common_sample",
        table.n.nunique() == table.sample_sha256.nunique() == 1,
    )
    check(
        "common_sample_is_full_validation",
        bool(common_mask.all()),
        "Current platform coverage is 100%; final comparison equals all full-validation candidate samples.",
    )
    deltas = []
    for baseline, candidate, interpretation in [
        ("M3", "M4", "same C: LightGBM vs Ridge"),
        ("M1", "M3", "Ridge: C vs D"),
        ("M2", "M4", "LightGBM: C vs D"),
    ]:
        result = relative_mae_improvement(table, baseline=baseline, candidate=candidate)
        result.update(
            {
                "comparison": interpretation,
                "rmse_improvement_minutes": float(
                    table.loc[baseline, "rmse_minutes"]
                    - table.loc[candidate, "rmse_minutes"]
                ),
                "acc_improvement_percentage_points": float(
                    table.loc[candidate, "acc_at_10_pct"]
                    - table.loc[baseline, "acc_at_10_pct"]
                ),
                "bias_change_minutes": float(
                    table.loc[candidate, "bias_minutes"]
                    - table.loc[baseline, "bias_minutes"]
                ),
            }
        )
        deltas.append(result)
    pd.DataFrame(deltas).to_csv(
        out / "validation_differences.csv", index=False, encoding="utf-8-sig"
    )
    priority = ["M1", "M3", "M2", "M4"]
    best_main = min(
        priority,
        key=lambda name: (float(table.loc[name, "mae_minutes"]), priority.index(name)),
    )
    local_table = pd.DataFrame(
        {"split": "validation", "y_minutes": validation.y_minutes},
        index=validation.index,
    )
    for name, raw in selected_raw.items():
        local_table[f"{name}_raw_minutes"] = raw
        local_table[f"{name}_final_minutes"] = finalize_predictions(raw, "nonnegative")
    local_table.to_csv(
        local / "selected_validation_predictions.csv.gz", compression="gzip"
    )
    check("prepared_data_unchanged", digest(source) == source_hash)
    run = {
        "stage": 7,
        "source_sha256": source_hash,
        "metric_source_sha256": metric_hash,
        "training_rows": len(train),
        "validation_rows": len(validation),
        "seed": 42,
        "threads": 1,
        "candidate_count": len(rows),
        "failures": sum((row["status"] != "success" for row in rows)),
        "best_main_model_by_validation_MAE": best_main,
        "test_labels_loaded": False,
        "test_evaluated": False,
        "S1_run": False,
        "platform_calibration_fit": False,
        "extra_fixed_M4_D_experiment_run": False,
        "default_lightgbm_metric_disabled": True,
        "early_stop_only_metric": "mae_nonnegative",
        "max_rounds": 600,
        "patience": 50,
        "training_objective": "squared_error",
        "elapsed_seconds": time.perf_counter() - started,
        "process_rss_mib": process.memory_info().rss / 2**20,
        "process_peak_working_set_mib": getattr(
            process.memory_info(), "peak_wset", process.memory_info().rss
        )
        / 2**20,
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "lightgbm": lgb.__version__,
            "psutil": psutil.__version__,
        },
        "os": platform.platform(),
        "cpu": platform.processor(),
        "primary_metric": "clipped_prediction_validation_MAE_minutes",
        "checks_passed": len(checks),
    }
    (out / "run_manifest.json").write_text(
        json.dumps(run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        table[
            ["n", "mae_minutes", "rmse_minutes", "acc_at_10_pct", "bias_minutes"]
        ].to_string()
    )
    print(f"Selected main model: {best_main}")


if __name__ == "__main__":
    main()
