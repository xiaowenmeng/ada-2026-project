"""Fit fixed-setting supplementary models and a training-only platform offset.

OpenAI Codex assisted with implementation.
"""

from pathlib import Path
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
from common.io import file_digest as digest, write_json
from common.data_preparation import FEATURE_GROUPS
from common.metrics import (
    evaluate_methods,
    finalize_predictions,
    relative_mae_improvement,
)
from common.model_selection import fit_preprocessor

OUT = ROOT / "results/supplementary"
LOCAL = ROOT / "data/processed/supplementary"


def main():
    if OUT.exists() or LOCAL.exists():
        raise FileExistsError(
            "Supplementary outputs exist; nothing overwritten or retrained."
        )
    started = time.perf_counter()
    np.random.seed(42)
    OUT.mkdir()
    LOCAL.mkdir()
    checks = []

    def check(name, condition, detail=""):
        checks.append({"check": name, "passed": bool(condition), "detail": detail})
        pd.DataFrame(checks).to_csv(
            OUT / "checks.csv", index=False, encoding="utf-8-sig"
        )
        if not condition:
            raise ValueError(f"Supplementary analysis stopped at {name}: {detail}")

    prior = ROOT / "results/model_selection"
    prior_local = ROOT / "data/processed/model_selection"
    source = ROOT / "data/processed/prepared_orders.csv.gz"
    configs = json.loads((prior / "selected_configs.json").read_text(encoding="utf-8"))
    prior_run = json.loads((prior / "run_manifest.json").read_text(encoding="utf-8"))
    preparation = json.loads(
        (ROOT / "results/preparation_manifest.json").read_text(encoding="utf-8")
    )
    records = json.loads((prior / "preprocessing.json").read_text(encoding="utf-8"))
    check(
        "prepared_hash_matches_preparation_and_stage7",
        digest(source) == preparation["prepared_sha256"] == prior_run["source_sha256"],
    )
    check(
        "metrics_source_unchanged",
        digest(ROOT / "code/common/metrics.py") == prior_run["metric_source_sha256"],
    )
    check(
        "stage7_corrected_all_success",
        len(pd.read_csv(prior / "candidate_validation.csv")) == 18
        and pd.read_csv(prior / "candidate_validation.csv").status.eq("success").all()
        and pd.read_csv(prior / "checks.csv").passed.all(),
    )
    check("M4_remains_selected", prior_run["best_main_model_by_validation_MAE"] == "M4")
    check(
        "feature_groups_match_manifest", FEATURE_GROUPS == preparation["feature_groups"]
    )
    check(
        "H_is_exactly_C_plus_history",
        FEATURE_GROUPS["H"] == FEATURE_GROUPS["C"] + ["had_prior_dispatch"],
    )
    params = json.loads(configs["M4"]["parameters_json"])
    rounds = int(configs["M4"]["best_iteration"])
    check(
        "saved_M4_config_consistent",
        params["num_leaves"] == configs["M4"]["num_leaves"]
        and params["min_data_in_leaf"] == configs["M4"]["min_child_samples"]
        and params["lambda_l2"] == configs["M4"]["reg_lambda"],
    )
    check(
        "seed_threads_and_learning_rate_fixed",
        params["seed"] == 42
        and params["num_threads"] == 1
        and params["learning_rate"] == 0.05
        and all(
            params[k] == 42
            for k in ["data_random_seed", "feature_fraction_seed", "bagging_seed"]
        ),
    )
    # Read membership alone, then skip ALL test rows before parsing target/features.
    membership = (
        pd.read_csv(source, usecols=["split"])["split"]
        .isin(["train", "validation"])
        .to_numpy()
    )
    data = pd.read_csv(
        source,
        usecols=["order_id", "split", "y_minutes", "p_minutes"] + FEATURE_GROUPS["H"],
        skiprows=lambda row: row > 0 and not membership[row - 1],
        dtype={"area_id": str},
    )
    train = data.loc[data.split.eq("train")].set_index("order_id")
    validation = data.loc[data.split.eq("validation")].set_index("order_id")
    check(
        "only_train_validation_loaded", data.split.isin(["train", "validation"]).all()
    )
    check(
        "fixed_sample_counts",
        len(train) == prior_run["training_rows"]
        and len(validation) == prior_run["validation_rows"],
    )
    check(
        "IDs_unique_nonmissing_disjoint",
        all(x.index.is_unique and not x.index.hasnans for x in [train, validation])
        and train.index.intersection(validation.index).empty,
    )
    check(
        "targets_finite",
        np.isfinite(train.y_minutes).all() and np.isfinite(validation.y_minutes).all(),
    )
    check(
        "history_binary",
        train.had_prior_dispatch.isin([0, 1]).all()
        and validation.had_prior_dispatch.isin([0, 1]).all(),
    )
    saved = pd.read_csv(
        prior_local / "selected_validation_predictions.csv.gz"
    ).set_index("order_id")
    check("saved_validation_IDs_and_order_exact", saved.index.equals(validation.index))
    check(
        "saved_validation_targets_match",
        np.allclose(saved.y_minutes, validation.y_minutes, atol=1e-12, rtol=0),
    )
    restored_raw = {}
    # Restore every selected artifact without fitting any M1--M4 model or preprocessor.
    for method, config in configs.items():
        group = config["group"]
        record = next(r for r in records if r["method"] == method)
        with (prior_local / f"{method}_preprocessor.pkl").open("rb") as stream:
            prep = pickle.load(stream)
        names = prep.get_feature_names_out().tolist()
        numeric = [col for col in FEATURE_GROUPS[group] if col != "area_id"]
        check(
            f"{method}_saved_preprocessor_metadata",
            names == record["transformed_features"]
            and prep.feature_names_in_.tolist() == FEATURE_GROUPS[group]
            and np.array_equal(
                prep.named_transformers_["numeric"].named_steps["impute"].statistics_,
                record["training_imputer_medians"],
            ),
        )
        check(
            f"{method}_imputer_training_medians",
            np.allclose(
                prep.named_transformers_["numeric"].named_steps["impute"].statistics_,
                train[numeric].median(),
                atol=1e-12,
                rtol=0,
            ),
        )
        if group == "C":
            cats = (
                prep.named_transformers_["area"]
                .named_steps["onehot"]
                .categories_[0]
                .tolist()
            )
            check(
                f"{method}_onehot_training_categories",
                cats == record["training_area_categories"]
                and set(cats) == set(train.area_id.unique()),
            )
        if config["family"] == "Ridge":
            check(
                f"{method}_saved_scaler_training_count",
                prep.named_transformers_["numeric"].named_steps["scale"].n_samples_seen_
                == len(train),
            )
            with (prior_local / f"{method}_model.pkl").open("rb") as stream:
                model = pickle.load(stream)
            check(f"{method}_saved_alpha", model.alpha == config["alpha"])
        else:
            model_text = (prior_local / f"{method}_model.txt").read_text(
                encoding="utf-8"
            )
            model = lgb.Booster(model_str=model_text)
            # This installed Booster(model_str=...) exposes an empty .params;
            # verify the canonical parameter block actually stored in the text.
            stored_params = dict(
                line[1:-1].split(": ", 1)
                for line in model_text.splitlines()
                if line.startswith("[") and line.endswith("]") and ": " in line
            )
            expected_params = json.loads(config["parameters_json"])
            parameter_keys = [
                "num_leaves",
                "min_data_in_leaf",
                "lambda_l2",
                "learning_rate",
                "num_threads",
                "bagging_seed",
                "feature_fraction_seed",
                "data_random_seed",
                "bagging_fraction",
                "bagging_freq",
                "feature_fraction",
                "deterministic",
                "force_col_wise",
                "feature_pre_filter",
            ]
            check(
                f"{method}_saved_model_rounds_features_params",
                model.current_iteration() == config["best_iteration"]
                and model.feature_name() == names
                and stored_params["objective"] == expected_params["objective"]
                and all(
                    float(stored_params[k]) == expected_params[k]
                    for k in parameter_keys
                ),
            )
        x_val = prep.transform(validation[FEATURE_GROUPS[group]])
        raw = (
            model.predict(x_val, num_threads=1)
            if config["family"] == "LightGBM"
            else model.predict(x_val)
        )
        error = float(np.max(np.abs(raw - saved[f"{method}_raw_minutes"].to_numpy())))
        check(
            f"{method}_restored_all_validation_predictions",
            error <= 1e-12,
            f"max_abs_minutes={error:.17g}; all validation orders",
        )
        check(
            f"{method}_saved_clipped_predictions",
            np.allclose(
                np.maximum(0, raw), saved[f"{method}_final_minutes"], atol=1e-12, rtol=0
            ),
        )
        restored_raw[method] = pd.Series(raw, index=validation.index)
    new_raw, new_records, training_runs = {}, [], []
    for method, group in [("S1_LightGBM_H", "H"), ("D_fixed_M4", "D")]:
        timer = time.perf_counter()
        features = FEATURE_GROUPS[group]
        prep, x_train = fit_preprocessor(train[features], group, "LightGBM")
        x_val = prep.transform(validation[features])
        numeric = [col for col in features if col != "area_id"]
        stats = prep.named_transformers_["numeric"].named_steps["impute"].statistics_
        check(
            f"{method}_training_only_imputation",
            np.allclose(stats, train[numeric].median(), atol=1e-12, rtol=0),
        )
        categories = (
            prep.named_transformers_["area"]
            .named_steps["onehot"]
            .categories_[0]
            .tolist()
            if group == "H"
            else []
        )
        if group == "H":
            check(
                f"{method}_training_only_onehot",
                set(categories) == set(train.area_id.unique()),
            )
        check(
            f"{method}_finite_exact_whitelist",
            prep.feature_names_in_.tolist() == features
            and np.isfinite(x_train).all()
            and np.isfinite(x_val).all(),
        )
        names = prep.get_feature_names_out().tolist()
        fit_start = time.perf_counter()
        # No validation dataset, evaluator, callbacks, early stopping or search.
        dataset = lgb.Dataset(
            x_train, label=train.y_minutes.to_numpy(), feature_name=names, params=params
        )
        model = lgb.train(dict(params), dataset, num_boost_round=rounds)
        fit_seconds = time.perf_counter() - fit_start
        check(
            f"{method}_fixed_rounds_no_early_stop",
            model.current_iteration() == rounds
            and model.num_trees() == rounds
            and model.best_iteration == 0,
        )
        raw = pd.Series(
            model.predict(x_val, num_iteration=rounds, num_threads=1),
            index=validation.index,
        )
        check(f"{method}_all_predictions_finite", np.isfinite(raw).all())
        with (LOCAL / f"{method}_preprocessor.pkl").open("wb") as stream:
            pickle.dump(prep, stream)
        (LOCAL / f"{method}_model.txt").write_text(
            model.model_to_string(num_iteration=rounds), encoding="utf-8"
        )
        with (LOCAL / f"{method}_preprocessor.pkl").open("rb") as stream:
            loaded_prep = pickle.load(stream)
        loaded_model = lgb.Booster(
            model_str=(LOCAL / f"{method}_model.txt").read_text(encoding="utf-8")
        )
        loaded_x = loaded_prep.transform(validation[features])
        check(
            f"{method}_preprocessor_roundtrip_all_validation",
            np.array_equal(x_val, loaded_x),
        )
        restored = loaded_model.predict(loaded_x, num_iteration=rounds, num_threads=1)
        error = float(np.max(np.abs(restored - raw.to_numpy())))
        check(
            f"{method}_model_roundtrip_all_validation",
            error == 0,
            f"max_abs_minutes={error:.17g}",
        )
        new_raw[method] = raw
        new_records.append(
            {
                "method": method,
                "group": group,
                "fit_split": "train",
                "fit_rows": len(train),
                "raw_features": features,
                "numeric_features": numeric,
                "transformed_features": names,
                "training_imputer_medians": stats.tolist(),
                "training_area_categories": categories,
                "numeric_standardized": False,
                "unknown_area_rule": "ignore",
                "validation_unknown_area_count": (
                    int((~validation.area_id.isin(categories)).sum())
                    if group == "H"
                    else 0
                ),
            }
        )
        training_runs.append(
            {
                "method": method,
                "parameters": params,
                "num_boost_round": rounds,
                "actual_iterations": model.current_iteration(),
                "fit_rows": len(train),
                "validation_used_in_fit": False,
                "early_stopping": False,
                "tuning": False,
                "fit_seconds": fit_seconds,
                "elapsed_seconds": time.perf_counter() - timer,
            }
        )
        write_json(OUT / "training_runs.json", training_runs)
        write_json(OUT / "preprocessing.json", new_records)
        print(
            f"{method}: {rounds} fixed rounds; fit {fit_seconds:.3f}s; full validation roundtrip exact.",
            flush=True,
        )
    valid_train = train.y_minutes.notna() & train.p_minutes.notna()
    check(
        "platform_no_infinities",
        not np.isinf(train.p_minutes).any()
        and not np.isinf(validation.p_minutes).any(),
    )
    # Deliberately use RAW p, including valid negative values, before any clipping.
    c = float(
        np.median((train.y_minutes - train.p_minutes).loc[valid_train].to_numpy())
    )
    check(
        "calibration_training_only_finite",
        int(valid_train.sum()) > 0 and np.isfinite(c),
    )
    calibration = {
        "formula": "c=median(y-p); q=max(0,p+c)",
        "fit_split": "train",
        "p_preclipped": False,
        "training_rows": len(train),
        "training_valid_rows": int(valid_train.sum()),
        "training_valid_negative_p_count": int(
            train.p_minutes.loc[valid_train].lt(0).sum()
        ),
        "c_minutes": c,
        "c_seconds": c * 60,
        "validation_fit": False,
        "validation_covered_rows": int(validation.p_minutes.notna().sum()),
        "validation_coverage_pct": float(100 * validation.p_minutes.notna().mean()),
    }
    write_json(OUT / "calibration.json", calibration)
    m4 = restored_raw["M4"]

    def score(predictions, sample_name, common_mask=None):
        rules = {
            name: "raw" if name == "platform_raw" else "nonnegative"
            for name in predictions
        }
        table = evaluate_methods(
            validation.y_minutes,
            predictions,
            rules=rules,
            sample_name=sample_name,
            common_mask=common_mask,
        )
        mask = (
            pd.Series(True, index=validation.index)
            if common_mask is None
            else common_mask
        )
        table["negative_final_count"] = [
            int(
                finalize_predictions(predictions[name], rules[name])
                .loc[mask]
                .lt(0)
                .sum()
            )
            for name in table.index
        ]
        check(
            f"{sample_name}_same_orders",
            table.n.nunique() == table.sample_sha256.nunique() == 1,
        )
        return table

    full = score({"M4": m4, **new_raw}, "validation_full_valid_orders")
    platform_predictions = {
        "platform_raw": validation.p_minutes,
        "platform_nonnegative": validation.p_minutes,
        "platform_calibrated": validation.p_minutes + c,
        "M4": m4,
    }
    common = score(
        platform_predictions,
        "validation_common_platform_covered",
        validation.p_minutes.notna(),
    )
    common["platform_coverage_pct"] = calibration["validation_coverage_pct"]
    for table, filename in [
        (full, "supplementary_validation_metrics.csv"),
        (common, "platform_validation_metrics.csv"),
    ]:
        table.to_csv(OUT / filename, encoding="utf-8-sig", float_format="%.17g")
    check(
        "M4_matches_stage7_full_precision_metrics",
        all(
            abs(full.loc["M4", col] - configs["M4"][col]) <= 1e-12
            for col in ["mae_minutes", "rmse_minutes", "acc_at_10_pct", "bias_minutes"]
        ),
    )
    old_common = pd.read_csv(prior / "validation_comparison.csv").set_index("method")
    check(
        "common_sample_matches_stage7",
        common.loc["M4", "sample_sha256"] == old_common.loc["M4", "sample_sha256"],
    )
    deltas = []
    for table, baseline, candidate, purpose in [
        (full, "M4", "S1_LightGBM_H", "history_supplement"),
        (full, "D_fixed_M4", "M4", "context_fixed_M4_settings"),
        (common, "platform_raw", "platform_nonnegative", "platform_clipping"),
        (common, "platform_raw", "platform_calibrated", "raw_to_calibrated"),
        (
            common,
            "platform_nonnegative",
            "platform_calibrated",
            "nonnegative_to_calibrated",
        ),
        (common, "platform_raw", "M4", "raw_to_main"),
        (common, "platform_nonnegative", "M4", "nonnegative_to_main"),
        (common, "platform_calibrated", "M4", "calibrated_to_main"),
    ]:
        row = relative_mae_improvement(table, baseline=baseline, candidate=candidate)
        row["comparison"] = purpose
        row["rmse_improvement_minutes"] = float(
            table.loc[baseline, "rmse_minutes"] - table.loc[candidate, "rmse_minutes"]
        )
        row["rmse_improvement_seconds"] = row["rmse_improvement_minutes"] * 60
        row["acc_improvement_percentage_points"] = float(
            table.loc[candidate, "acc_at_10_pct"] - table.loc[baseline, "acc_at_10_pct"]
        )
        row["bias_change_minutes"] = float(
            table.loc[candidate, "bias_minutes"] - table.loc[baseline, "bias_minutes"]
        )
        row["bias_change_seconds"] = row["bias_change_minutes"] * 60
        for col in ["negative_raw_count", "negative_final_count"]:
            row[f"{col}_change"] = int(
                table.loc[candidate, col] - table.loc[baseline, col]
            )
        deltas.append(row)
    pd.DataFrame(deltas).to_csv(
        OUT / "validation_differences.csv",
        index=False,
        encoding="utf-8-sig",
        float_format="%.17g",
    )
    local_predictions = pd.DataFrame(
        {"split": "validation", "y_minutes": validation.y_minutes},
        index=validation.index,
    )
    for name, raw in {**new_raw, **platform_predictions}.items():
        local_predictions[f"{name}_raw_minutes"] = raw
        local_predictions[f"{name}_final_minutes"] = finalize_predictions(
            raw, "raw" if name == "platform_raw" else "nonnegative"
        )
    local_predictions.to_csv(
        LOCAL / "validation_predictions.csv.gz",
        compression="gzip",
        float_format="%.17g",
    )
    write_json(LOCAL / "calibration.json", calibration)
    write_json(
        OUT / "method_configs.json",
        {
            "main_model": "M4",
            "selected_configs": configs,
            "B1_OLS": json.loads(
                (ROOT / "results/baselines/ols_model.json").read_text(encoding="utf-8")
            ),
            "supplementary_training": training_runs,
            "calibration": calibration,
            "supplements_eligible_for_main_selection": False,
        },
    )
    settings = {
        "main_model": "M4",
        "test_dates": ["2022-10-23", "2022-10-24"],
        "merge_train_validation_or_refit_for_test": False,
        "calibration_c_minutes": c,
        "test_methods": [
            "B1_distance_OLS",
            "platform_raw",
            "platform_nonnegative",
            "platform_calibrated",
            "M1",
            "M2",
            "M3",
            "M4",
            "S1_LightGBM_H",
            "D_fixed_M4",
        ],
        "feature_groups": FEATURE_GROUPS,
        "groups": {
            "sender_to_recipient_km": [
                "[0,1)",
                "[1,2)",
                "[2,3)",
                "[3,5)",
                "[5,+inf)",
                "missing",
            ],
            "had_prior_dispatch": [0, 1],
            "grab_time_Asia_Shanghai": ["[11:00,13:00)", "[17:00,20:00)", "other"],
            "date": ["2022-10-23", "2022-10-24"],
            "platform": ["valid p<0", "valid p>=0", "missing: coverage only"],
        },
    }
    write_json(OUT / "evaluation_config.json", settings)
    run = {
        "stage": 8,
        "status": "complete",
        "training_rows": len(train),
        "validation_rows": len(validation),
        "test_labels_loaded": False,
        "test_evaluated": False,
        "test_target_parsing": "split-only membership pass then skiprows excludes every test row",
        "new_model_fits": 2,
        "M1_M4_retrained": False,
        "new_search": False,
        "seed": 42,
        "threads": 1,
        "checks_passed": len(checks),
        "elapsed_seconds": time.perf_counter() - started,
        "versions": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "lightgbm": lgb.__version__,
            "scikit_learn": sklearn.__version__,
            "psutil": psutil.__version__,
        },
        "os": platform.platform(),
        "peak_working_set_mib": getattr(
            psutil.Process().memory_info(),
            "peak_wset",
            psutil.Process().memory_info().rss,
        )
        / 2**20,
    }
    write_json(OUT / "run_manifest.json", run)
    print(
        full[
            ["n", "mae_minutes", "rmse_minutes", "acc_at_10_pct", "bias_minutes"]
        ].to_string()
    )


if __name__ == "__main__":
    main()
