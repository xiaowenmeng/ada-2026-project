"""Evaluate saved models and baselines on the two held-out dates.

OpenAI Codex assisted with implementation.
"""

from pathlib import Path
import hashlib
import json
import os
import pickle
import platform
import sys
import time

for variable in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[variable] = "1"

import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil
import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from common.baselines import predict_distance_ols
from common.data_preparation import FEATURE_GROUPS
from common.metrics import (
    evaluate_methods,
    finalize_predictions,
    relative_mae_improvement,
)
from common.io import read_json, write_json

OUT = ROOT / "results/test"
LOCAL = ROOT / "data/processed/test"
SUPPLEMENTARY = ROOT / "results/supplementary"
METRICS = ["mae_minutes", "rmse_minutes", "acc_at_10_pct", "bias_minutes"]
PLATFORMS = ["platform_raw", "platform_nonnegative", "platform_calibrated"]
FOCUS = ["M4", *PLATFORMS]
PAIRS = [
    ("M3", "M4", "same_C_model"),
    ("M1", "M3", "Ridge_context_selected_settings"),
    ("M2", "M4", "LightGBM_context_selected_settings"),
    ("D_fixed_M4", "M4", "context_fixed_M4_settings"),
    ("M4", "S1_LightGBM_H", "history_supplement"),
    ("B1_distance_OLS", "M4", "OLS_to_main"),
    ("platform_raw", "M4", "raw_to_main"),
    ("platform_nonnegative", "M4", "nonnegative_to_main"),
    ("platform_calibrated", "M4", "calibrated_to_main"),
    ("platform_raw", "platform_calibrated", "raw_to_calibrated"),
    ("platform_nonnegative", "platform_calibrated", "nonnegative_to_calibrated"),
]


def save_csv(frame, filename):
    frame.to_csv(
        OUT / filename,
        index=False,
        encoding="utf-8-sig",
        float_format="%.17g",
        na_rep="",
    )


def distance_groups(distance):
    return (
        pd.cut(
            distance,
            bins=[0, 1, 2, 3, 5, np.inf],
            right=False,
            labels=["[0,1)", "[1,2)", "[2,3)", "[3,5)", "[5,+inf)"],
        )
        .astype(object)
        .fillna("missing")
    )


def time_groups(seconds):
    return pd.Series(
        np.select(
            [
                (seconds >= 11 * 3600) & (seconds < 13 * 3600),
                (seconds >= 17 * 3600) & (seconds < 20 * 3600),
            ],
            ["[11:00,13:00)", "[17:00,20:00)"],
            default="other",
        ),
        index=seconds.index,
    )


def differences(table, pairs):
    rows = []
    for baseline, candidate, comparison in pairs:
        if int(table.loc[baseline, "n"]) == 0:
            row = {
                "baseline": baseline,
                "candidate": candidate,
                "comparison": comparison,
                "n": 0,
                "sample_name": table.loc[baseline, "sample_name"],
                "sample_sha256": table.loc[baseline, "sample_sha256"],
                "status": "not_evaluable",
                "relative_mae_improvement_status": "not_evaluable",
                **{
                    key: None
                    for key in [
                        "mae_improvement_minutes",
                        "mae_improvement_seconds",
                        "relative_mae_improvement_pct",
                        "rmse_improvement_minutes",
                        "rmse_improvement_seconds",
                        "acc_improvement_percentage_points",
                        "bias_change_minutes",
                        "bias_change_seconds",
                    ]
                },
            }
        else:
            row = relative_mae_improvement(
                table, baseline=baseline, candidate=candidate
            )
            row.update(
                {
                    "comparison": comparison,
                    "status": "evaluated",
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
            row["rmse_improvement_seconds"] = row["rmse_improvement_minutes"] * 60
            row["bias_change_seconds"] = row["bias_change_minutes"] * 60
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    if OUT.exists() or LOCAL.exists():
        raise FileExistsError(
            "Test output exists; no output overwritten or evaluation rerun."
        )
    OUT.mkdir()
    LOCAL.mkdir()
    started = time.perf_counter()
    checks, coverage = [], []

    def check(name, condition, detail=""):
        checks.append({"check": name, "passed": bool(condition), "detail": detail})
        save_csv(pd.DataFrame(checks), "checks.csv")
        if not condition:
            raise ValueError(f"Test evaluation stopped: {name}; {detail}")

    settings = read_json(SUPPLEMENTARY / "evaluation_config.json")
    config = read_json(SUPPLEMENTARY / "method_configs.json")
    calibration = read_json(SUPPLEMENTARY / "calibration.json")
    prep_records = read_json(SUPPLEMENTARY / "preprocessing.json")
    model_records = read_json(ROOT / "results/model_selection/preprocessing.json")
    check(
        "main_model_and_no_refit_frozen",
        settings["main_model"] == config["main_model"] == "M4"
        and not settings["merge_train_validation_or_refit_for_test"]
        and not config["supplements_eligible_for_main_selection"],
    )
    check(
        "calibration_c_identical_in_all_frozen_records",
        calibration == config["calibration"]
        and calibration
        == read_json(ROOT / "data/processed/supplementary/calibration.json")
        and calibration["c_minutes"] == settings["calibration_c_minutes"]
        and calibration["fit_split"] == "train",
    )
    check(
        "configs_feature_groups_and_split_summary_frozen",
        FEATURE_GROUPS == settings["feature_groups"]
        and config["selected_configs"]
        == read_json(ROOT / "results/model_selection/selected_configs.json"),
    )
    source = ROOT / "data/processed/prepared_orders.csv.gz"
    members = pd.read_csv(source, usecols=["order_id", "split"])
    test_ids = pd.Index(
        members.loc[members.split.eq("test"), "order_id"], name="order_id"
    )
    check(
        "all_prepared_IDs_unique_disjoint",
        members.order_id.notna().all() and members.order_id.is_unique,
    )
    membership = members.split.eq("test").to_numpy()
    columns = [
        "order_id",
        "split",
        "y_minutes",
        "p_minutes",
        "grab_time",
        "grab_date_local",
    ] + FEATURE_GROUPS["H"]
    test = pd.read_csv(
        source,
        usecols=columns,
        skiprows=lambda row: row > 0 and not membership[row - 1],
        dtype={"area_id": str},
    ).set_index("order_id")
    split_summary = pd.read_csv(ROOT / "results/split_summary.csv").set_index("split")
    check(
        "test_count_is_stage3_frozen_139779",
        len(test) == split_summary.loc["test", "records"] == 139779,
    )
    check(
        "test_IDs_and_order_exact",
        test.index.equals(test_ids) and test.index.is_unique and not test.index.hasnans,
    )
    check("only_original_test_rows_loaded", test.split.eq("test").all())
    check(
        "test_target_finite_positive",
        np.isfinite(test.y_minutes).all() and test.y_minutes.gt(0).all(),
    )
    check(
        "no_infinite_inputs_or_platform",
        not np.isinf(
            test[
                [x for x in FEATURE_GROUPS["H"] if x != "area_id"] + ["p_minutes"]
            ].to_numpy()
        ).any(),
    )
    local_time = pd.to_datetime(test.grab_time, unit="s", utc=True).dt.tz_convert(
        "Asia/Shanghai"
    )
    dates = local_time.dt.strftime("%Y-%m-%d")
    check(
        "test_dates_match_frozen_and_prepared_dates",
        sorted(dates.unique()) == settings["test_dates"]
        and dates.eq(test.grab_date_local).all(),
    )
    check(
        "history_binary_and_distances_nonnegative",
        test.had_prior_dispatch.isin([0, 1]).all()
        and test.sender_to_recipient_km.dropna().ge(0).all(),
    )
    # Explicit synthetic boundary checks using the unchanged shared metrics.
    boundary = evaluate_methods(
        pd.Series([20.0, 20.0, 20.0], index=["a", "b", "c"]),
        {"boundary": pd.Series([10.0, 30.0, 30.000001], index=["a", "b", "c"])},
        rules={"boundary": "raw"},
        sample_name="synthetic_ACC_boundary",
    )
    check(
        "ACC_includes_exact_plus_minus_10",
        np.isclose(
            boundary.loc["boundary", "acc_at_10_pct"], 100 * 2 / 3, atol=1e-12, rtol=0
        ),
    )
    check(
        "distance_left_closed_boundaries",
        distance_groups(pd.Series([0.0, 1.0, 2.0, 3.0, 5.0, np.nan])).tolist()
        == settings["groups"]["sender_to_recipient_km"],
    )
    check(
        "time_left_closed_boundaries",
        time_groups(pd.Series([11 * 3600, 13 * 3600, 17 * 3600, 20 * 3600])).tolist()
        == ["[11:00,13:00)", "other", "[17:00,20:00)", "other"],
    )
    check(
        "clipping_keeps_missing_and_removes_negative",
        finalize_predictions(pd.Series([-1.0, 0.0, 1.0, np.nan]), "nonnegative")
        .iloc[:3]
        .tolist()
        == [0.0, 0.0, 1.0]
        and pd.isna(finalize_predictions(pd.Series([np.nan]), "nonnegative").iloc[0]),
    )
    predictions, prediction_runs = {}, []
    predictions["B1_distance_OLS"] = predict_distance_ols(
        config["B1_OLS"], test[FEATURE_GROUPS["D"]]
    )
    check(
        "OLS_parameters_identical_to_stage6",
        config["B1_OLS"] == read_json(ROOT / "results/baselines/ols_model.json"),
    )
    for method in ["M1", "M2", "M3", "M4", "S1_LightGBM_H", "D_fixed_M4"]:
        timer = time.perf_counter()
        supplementary = method in ["S1_LightGBM_H", "D_fixed_M4"]
        directory = ROOT / (
            "data/processed/supplementary"
            if supplementary
            else "data/processed/model_selection"
        )
        record = next(
            row
            for row in (prep_records if supplementary else model_records)
            if row["method"] == method
        )
        group = record["group"]
        features = FEATURE_GROUPS[group]
        with (directory / f"{method}_preprocessor.pkl").open("rb") as stream:
            prep = pickle.load(stream)
        check(
            f"{method}_exact_frozen_whitelist",
            record["raw_features"] == features == prep.feature_names_in_.tolist()
            and not set(features).intersection(
                {"y_minutes", "p_minutes", "grab_time", "arrive_time", "fetch_time"}
            ),
        )
        names = prep.get_feature_names_out().tolist()
        check(
            f"{method}_frozen_preprocessing_statistics",
            names == record["transformed_features"]
            and np.array_equal(
                prep.named_transformers_["numeric"].named_steps["impute"].statistics_,
                record["training_imputer_medians"],
            ),
        )
        unknown = 0
        if group in ["C", "H"]:
            encoder = prep.named_transformers_["area"].named_steps["onehot"]
            cats = encoder.categories_[0].tolist()
            check(
                f"{method}_frozen_categories_ignore_unknown",
                cats == record["training_area_categories"]
                and encoder.handle_unknown == "ignore",
            )
            unknown = int((~test.area_id.isin(cats)).sum())
        x = prep.transform(test[features])
        check(f"{method}_transformed_inputs_finite", np.isfinite(x).all())
        ridge = method in ["M1", "M3"]
        if ridge:
            with (directory / f"{method}_model.pkl").open("rb") as stream:
                model = pickle.load(stream)
            expected = config["selected_configs"][method]
            check(
                f"{method}_frozen_Ridge_parameters",
                model.alpha == expected["alpha"]
                and model.get_params(deep=False)
                == json.loads(expected["parameters_json"]),
            )
            raw = model.predict(x)
            rounds = None
        else:
            text = (directory / f"{method}_model.txt").read_text(encoding="utf-8")
            model = lgb.Booster(model_str=text)
            stored = dict(
                line[1:-1].split(": ", 1)
                for line in text.splitlines()
                if line.startswith("[") and line.endswith("]") and ": " in line
            )
            if supplementary:
                run = next(
                    r for r in config["supplementary_training"] if r["method"] == method
                )
                expected_params, rounds = run["parameters"], run["num_boost_round"]
            else:
                expected = config["selected_configs"][method]
                expected_params, rounds = (
                    json.loads(expected["parameters_json"]),
                    expected["best_iteration"],
                )
            check(
                f"{method}_frozen_tree_parameters_rounds",
                model.current_iteration() == rounds
                and model.feature_name() == names
                and all(
                    float(stored[k]) == expected_params[k]
                    for k in [
                        "num_leaves",
                        "min_data_in_leaf",
                        "lambda_l2",
                        "learning_rate",
                        "num_threads",
                        "data_random_seed",
                        "feature_fraction_seed",
                        "bagging_seed",
                    ]
                ),
            )
            raw = model.predict(x, num_iteration=rounds, num_threads=1)
        predictions[method] = pd.Series(raw, index=test.index)
        check(
            f"{method}_all_test_predictions_finite_aligned",
            np.isfinite(raw).all() and predictions[method].index.equals(test_ids),
        )
        prediction_runs.append(
            {
                "method": method,
                "group": group,
                "num_iteration": rounds,
                "prediction_rows": len(test),
                "fit_called": False,
                "transform_only": True,
                "unknown_area_count": unknown,
                "elapsed_seconds": time.perf_counter() - timer,
            }
        )
    c = calibration["c_minutes"]
    predictions.update(
        {
            "platform_raw": test.p_minutes,
            "platform_nonnegative": test.p_minutes,
            "platform_calibrated": test.p_minutes + c,
        }
    )
    predictions = {name: predictions[name] for name in settings["test_methods"]}
    check(
        "all_ten_frozen_methods_present",
        set(predictions) == set(settings["test_methods"]) and len(predictions) == 10,
    )
    rules = {
        name: "raw" if name == "platform_raw" else "nonnegative" for name in predictions
    }
    final = {
        name: finalize_predictions(raw, rules[name])
        for name, raw in predictions.items()
    }
    expressions = {
        name: (
            "p"
            if name in ["platform_raw", "platform_nonnegative"]
            else "p+c" if name == "platform_calibrated" else "saved_model_output"
        )
        for name in predictions
    }
    for name, raw in predictions.items():
        check(
            f"{name}_identity_and_clipping",
            raw.index.equals(test_ids)
            and np.array_equal(
                final[name].to_numpy(),
                (
                    raw.to_numpy()
                    if name == "platform_raw"
                    else np.maximum(0, raw.to_numpy())
                ),
                equal_nan=True,
            ),
        )
    mask = test.p_minutes.notna()
    independent = [name for name in predictions if name not in PLATFORMS]
    check(
        "independent_models_finite_full_test",
        all(np.isfinite(predictions[name]).all() for name in independent),
    )

    def score(names, selection, covered, sample_name):
        ids = test.index[selection]
        selected_mask = covered.loc[ids]
        selected_y = test.y_minutes.loc[ids]
        if int(selected_mask.sum()):
            result = evaluate_methods(
                selected_y,
                {name: predictions[name].loc[ids] for name in names},
                rules={name: rules[name] for name in names},
                sample_name=sample_name,
                common_mask=selected_mask,
            )
            check(
                f"{sample_name}_common_IDs_sample_hash",
                result.n.nunique() == result.sample_sha256.nunique() == 1,
            )
            result["status"] = "evaluated"
        else:
            result = pd.DataFrame(
                [
                    {
                        "method": name,
                        "sample_name": sample_name,
                        "sample_sha256": hashlib.sha256(b"").hexdigest(),
                        "n_input": len(ids),
                        "n": 0,
                        "n_excluded_common": len(ids),
                        "prediction_rule": rules[name],
                        **{col: None for col in METRICS},
                        "negative_raw_count": 0,
                        "status": "not_evaluable",
                    }
                    for name in names
                ]
            ).set_index("method")
        result["negative_final_count"] = [
            int(final[name].loc[ids].loc[selected_mask].lt(0).sum()) for name in names
        ]
        result["negative_raw_expression"] = [expressions[name] for name in names]
        return result

    all_rows = pd.Series(True, index=test.index)
    common = score(list(predictions), all_rows, mask, "test_common_platform_covered")
    full = score(independent, all_rows, all_rows, "test_full_valid_orders")
    save_csv(common.reset_index(), "overall_metrics_common.csv")
    save_csv(full.reset_index(), "overall_metrics_full_models.csv")
    overall_deltas = []
    for baseline, candidate, purpose in PAIRS:
        table = common if baseline in PLATFORMS or candidate in PLATFORMS else full
        delta = differences(table, [(baseline, candidate, purpose)])
        delta["scope"] = "common_platform" if table is common else "full_models"
        overall_deltas.append(delta)
    overall_deltas = pd.concat(overall_deltas, ignore_index=True)
    save_csv(overall_deltas, "overall_differences.csv")
    daily_tables, daily_deltas = [], []

    def coverage_row(dimension, label, selection):
        total = int(selection.sum())
        covered = int((selection & mask).sum())
        return {
            "dimension": dimension,
            "group": str(label),
            "n_total": total,
            "n_platform_valid": covered,
            "n_platform_missing": total - covered,
            "coverage_pct": None if total == 0 else 100 * covered / total,
            "valid_raw_p_negative": int(
                (selection & mask & test.p_minutes.lt(0)).sum()
            ),
            "valid_raw_p_nonnegative": int(
                (selection & mask & test.p_minutes.ge(0)).sum()
            ),
        }

    coverage.append(coverage_row("overall", "all_test", all_rows))
    for date in settings["test_dates"]:
        selection = dates.eq(date)
        for scope, names, covered in [
            ("common_platform", list(predictions), mask),
            ("full_models", independent, all_rows),
        ]:
            table = score(names, selection, covered, f"test_{date}_{scope}")
            shown = table.reset_index().assign(date=date, scope=scope)
            daily_tables.append(shown)
            relevant = [
                (b, n, p)
                for b, n, p in PAIRS
                if (b in PLATFORMS or n in PLATFORMS) == (scope == "common_platform")
            ]
            daily_deltas.append(
                differences(table, relevant).assign(date=date, scope=scope)
            )
    daily = pd.concat(daily_tables, ignore_index=True)
    daily_diff = pd.concat(daily_deltas, ignore_index=True)
    save_csv(daily, "daily_metrics.csv")
    save_csv(daily_diff, "daily_differences.csv")
    seconds = (
        local_time.dt.hour * 3600 + local_time.dt.minute * 60 + local_time.dt.second
    )
    groups = {
        "sender_to_recipient_km": distance_groups(test.sender_to_recipient_km),
        "had_prior_dispatch": test.had_prior_dispatch,
        "grab_time_Asia_Shanghai": time_groups(seconds),
        "date": dates,
        "platform": pd.Series(
            np.select(
                [~mask, test.p_minutes.lt(0)],
                ["missing: coverage only", "valid p<0"],
                default="valid p>=0",
            ),
            index=test.index,
        ),
    }
    grouped_metrics, grouped_diff = [], []
    for dimension, labels in settings["groups"].items():
        values = groups[dimension]
        memberships = [values.eq(label) for label in labels]
        check(
            f"{dimension}_groups_partition_all_test_orders",
            np.all(
                np.column_stack([m.to_numpy() for m in memberships]).sum(axis=1) == 1
            ),
        )
        for label, selection in zip(labels, memberships):
            coverage.append(coverage_row(dimension, label, selection))
            table = score(
                FOCUS, selection, mask, f"test_group_{dimension}_{label}_common"
            )
            grouped_metrics.append(
                table.reset_index().assign(dimension=dimension, group=str(label))
            )
            grouped_diff.append(
                differences(
                    table, [(p, "M4", "platform_to_main") for p in PLATFORMS]
                ).assign(dimension=dimension, group=str(label))
            )
    group_metrics = pd.concat(grouped_metrics, ignore_index=True)
    group_diff = pd.concat(grouped_diff, ignore_index=True)
    save_csv(group_metrics, "group_metrics.csv")
    save_csv(group_diff, "group_differences.csv")
    save_csv(pd.DataFrame(coverage), "platform_coverage.csv")
    consistency = []
    for row in overall_deltas.itertuples():
        days = daily_diff.loc[daily_diff.comparison.eq(row.comparison)].set_index(
            "date"
        )
        record = {
            "comparison": row.comparison,
            "baseline": row.baseline,
            "candidate": row.candidate,
            "overall_mae_improvement_minutes": row.mae_improvement_minutes,
        }
        for field in [
            "mae_improvement_minutes",
            "rmse_improvement_minutes",
            "acc_improvement_percentage_points",
            "bias_change_minutes",
        ]:
            values = [float(days.loc[day, field]) for day in settings["test_dates"]]
            for day, value in zip(settings["test_dates"], values):
                record[f"{day}_{field}"] = value
            record[f"{field}_same_sign_both_days"] = bool(
                np.sign(values[0]) == np.sign(values[1])
            )
        consistency.append(record)
    consistency = pd.DataFrame(consistency)
    save_csv(consistency, "daily_direction_consistency.csv")
    # Independently calculate metrics from finalized per-order errors.
    for name in predictions:
        error = final[name].loc[mask].to_numpy() - test.y_minutes.loc[mask].to_numpy()
        manual = [
            np.mean(np.abs(error)),
            np.sqrt(np.mean(error**2)),
            100 * np.mean(np.abs(error) <= 10),
            np.mean(error),
        ]
        check(
            f"{name}_direct_error_metrics",
            np.allclose(
                common.loc[name, METRICS].to_numpy(dtype=float),
                manual,
                atol=1e-12,
                rtol=0,
            ),
        )
    aggregation = []

    def verify_aggregation(parts, target, label):
        for name, expected in target.iterrows():
            rows = parts.loc[parts.method.eq(name) & parts.n.gt(0)]
            weights = rows.n.to_numpy(dtype=float)
            values = {
                col: float(np.average(rows[col].to_numpy(dtype=float), weights=weights))
                for col in ["mae_minutes", "bias_minutes", "acc_at_10_pct"]
            }
            values["rmse_minutes"] = float(
                np.sqrt(
                    np.average(
                        rows.rmse_minutes.to_numpy(dtype=float) ** 2, weights=weights
                    )
                )
            )
            check(
                f"{label}_{name}_weighted_count_and_metrics",
                int(rows.n.sum()) == int(expected.n)
                and all(abs(values[col] - expected[col]) <= 1e-11 for col in METRICS),
            )
            for col in METRICS:
                aggregation.append(
                    {
                        "partition": label,
                        "method": name,
                        "metric": col,
                        "overall_value": expected[col],
                        "recomposed_value": values[col],
                        "absolute_difference": abs(values[col] - expected[col]),
                        "formula": (
                            "sqrt(sum(n*RMSE^2)/sum(n))"
                            if col == "rmse_minutes"
                            else "sum(n*metric)/sum(n)"
                        ),
                    }
                )

    verify_aggregation(
        daily.loc[daily.scope.eq("common_platform")], common, "daily_common"
    )
    verify_aggregation(daily.loc[daily.scope.eq("full_models")], full, "daily_full")
    for dimension in settings["groups"]:
        verify_aggregation(
            group_metrics.loc[group_metrics.dimension.eq(dimension)],
            common.loc[FOCUS],
            f"groups_{dimension}",
        )
    save_csv(pd.DataFrame(aggregation), "aggregation_checks.csv")
    local_predictions = test[
        ["split", "y_minutes", "p_minutes", "grab_date_local"]
    ].copy()
    for name in predictions:
        local_predictions[f"{name}_raw_minutes"] = predictions[name]
        local_predictions[f"{name}_final_minutes"] = final[name]
    local_path = LOCAL / "test_predictions.csv.gz"
    local_predictions.to_csv(local_path, compression="gzip", float_format="%.17g")
    restored = pd.read_csv(local_path, float_precision="round_trip").set_index(
        "order_id"
    )
    check(
        "saved_order_predictions_roundtrip_exact",
        restored.index.equals(test.index)
        and all(
            np.array_equal(
                restored[f"{name}_{kind}_minutes"].to_numpy(),
                series.to_numpy(),
                equal_nan=True,
            )
            for name in predictions
            for kind, series in [("raw", predictions[name]), ("final", final[name])]
        ),
    )
    check(
        "calibration_constant_not_changed",
        c == read_json(SUPPLEMENTARY / "calibration.json")["c_minutes"],
    )
    save_csv(pd.DataFrame(prediction_runs), "prediction_runs.csv")
    run = {
        "stage": 9,
        "status": "complete",
        "test_rows": len(test),
        "test_dates": settings["test_dates"],
        "main_model": "M4",
        "main_selection_changed": False,
        "model_fits": 0,
        "preprocessor_fits": 0,
        "calibration_fits": 0,
        "search": False,
        "c_minutes": c,
        "threads": 1,
        "frozen_seed": 42,
        "test_evaluated": True,
        "all_platform_samples_equal_full_test": bool(mask.all()),
        "checks_passed": len(checks),
        "elapsed_seconds": time.perf_counter() - started,
        "peak_working_set_mib": getattr(
            psutil.Process().memory_info(),
            "peak_wset",
            psutil.Process().memory_info().rss,
        )
        / 2**20,
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "lightgbm": lgb.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "os": platform.platform(),
    }
    write_json(OUT / "run_manifest.json", run)
    print(
        common[
            ["n", *METRICS, "negative_raw_count", "negative_final_count"]
        ].to_string(),
        flush=True,
    )
    print(
        overall_deltas[
            [
                "baseline",
                "candidate",
                "mae_improvement_seconds",
                "acc_improvement_percentage_points",
            ]
        ].to_string(index=False),
        flush=True,
    )
    print(
        f"COMPLETE: {len(test)} test orders; {len(checks)} checks; no fitting or rule changes.",
        flush=True,
    )


if __name__ == "__main__":
    main()
