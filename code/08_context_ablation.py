"""Refit and analyze the supplementary context ablation in Appendix D.

Both distances are retained across all eight subsets of acceptance time (T),
delivery area (R) and order age (A), for Ridge and LightGBM. Ridge fixes alpha
at 0.01; LightGBM reuses M4's parameters and 595 rounds without tuning or early
stopping. The script fits models, evaluates frozen predictions, computes exact
group Shapley contributions and paired courier-cluster intervals, and exports
the Appendix D table and diagnostic figures.

Run all stages (after the main pipeline's stage 07):
    python code/08_context_ablation.py --run-dir path/to/completed_run

Use --output-dir for a separate, new destination. With saved outputs, run
--stage fit, --stage evaluate and --stage analyze in that order. This is a
post-hoc supplementary experiment; it does not select or change the main model.

OpenAI Codex assisted with implementation and consolidation.
"""

from pathlib import Path
import argparse
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
import pickle
import platform
import sys
import time

for variable in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[variable] = "1"
sys.dont_write_bytecode = True
import lightgbm as lgb
import numpy as np
import pandas as pd
import psutil
import sklearn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT
HERE = RUN / "results/context_ablation"
DATA = RUN / "data/processed/prepared_orders.csv.gz"
sys.path.insert(0, str(ROOT / "code"))
from common.metrics import evaluate_methods
from common.data_preparation import FEATURE_GROUPS

DISTANCE = ["courier_to_sender_km", "sender_to_recipient_km"]
GROUPS = {
    "T": ["grab_time_sin", "grab_time_cos"],
    "R": ["area_id"],
    "A": ["order_age_minutes"],
}
SUBSETS = ["", "T", "R", "A", "TR", "TA", "RA", "TRA"]
ENDPOINTS = [("Ridge", ""), ("Ridge", "TRA"), ("LightGBM", ""), ("LightGBM", "TRA")]
SCOPES = [
    "validation",
    "validation_2022-10-21",
    "validation_2022-10-22",
    "test",
    "test_2022-10-23",
    "test_2022-10-24",
]


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def csv(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.17g")


def model_id(family, subset):
    return family + "_D" + ("_" + subset if subset else "")


def features(subset):
    selected = set(DISTANCE + [name for group in subset for name in GROUPS[group]])
    return [name for name in FEATURE_GROUPS["C"] if name in selected]


def required_inputs():
    """Saved artifacts from stages 02, 05, 06 and 07; no dated run dependency."""
    return [
        DATA,
        RUN / "results/preparation_manifest.json",
        RUN / "results/model_selection/selected_configs.json",
        RUN / "results/model_selection/run_manifest.json",
        RUN / "data/processed/model_selection/selected_validation_predictions.csv.gz",
        RUN / "data/processed/supplementary/validation_predictions.csv.gz",
        RUN / "data/processed/test/test_predictions.csv.gz",
        ROOT / "code/common/metrics.py",
        ROOT / "code/common/data_preparation.py",
        Path(__file__).resolve(),
    ]


def protected_snapshot():
    """Hash only read-only inputs, including the executing analysis code."""
    return {str(path): sha(path) for path in required_inputs()}


def verify_protected():
    before = read_json(HERE / "protected_before.json")
    after = protected_snapshot()
    diff = [
        name
        for name in sorted(before.keys() | after.keys())
        if before.get(name) != after.get(name)
    ]
    write_json(
        HERE / "integrity_check.json",
        {
            "checked_utc": now(),
            "protected_file_count": len(before),
            "changed_or_added_files": diff,
            "passed": not diff,
        },
    )
    if diff:
        raise AssertionError(f"Protected files changed: {diff}")


def check(name, condition, details=None):
    path = HERE / "checks.json"
    records = read_json(path) if path.exists() else []
    records.append(
        {"check": name, "passed": bool(condition), "details": details, "utc": now()}
    )
    write_json(path, records)
    if not condition:
        raise AssertionError(f"{name}: {details}")


def load_split(names):
    # The first pass reads membership only. Training excludes all test rows before
    # any test features or targets are parsed, matching the original protocol.
    membership = pd.read_csv(DATA, usecols=["split"])["split"].isin(names).to_numpy()
    columns = [
        "order_id",
        "courier_id",
        "grab_date_local",
        "split",
        "y_minutes",
    ] + FEATURE_GROUPS["C"]
    data = pd.read_csv(
        DATA,
        usecols=columns,
        dtype={"area_id": str, "courier_id": str},
        skiprows=lambda row: row > 0 and not membership[row - 1],
    )
    check("loaded_membership_" + "_".join(names), data.split.isin(names).all())
    check(
        "unique_order_ids_" + "_".join(names),
        data.order_id.notna().all() and data.order_id.is_unique,
    )
    check(
        "finite_targets_and_couriers_" + "_".join(names),
        np.isfinite(data.y_minutes).all() and data.courier_id.notna().all(),
    )
    return data.set_index("order_id")


def fit_preprocessor(train, subset, family):
    cols = features(subset)
    numeric = [name for name in cols if name != "area_id"]
    steps = [("impute", SimpleImputer(strategy="median"))]
    if family == "Ridge":
        steps.append(("scale", StandardScaler()))
    transformers = [("numeric", Pipeline(steps), numeric)]
    if "R" in subset:
        transformers.append(
            (
                "area",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(
                                strategy="constant", fill_value="__missing__"
                            ),
                        ),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                                dtype=np.float64,
                            ),
                        ),
                    ]
                ),
                ["area_id"],
            )
        )
    prep = ColumnTransformer(transformers, remainder="drop", sparse_threshold=0)
    transformed = np.asarray(prep.fit_transform(train[cols]), dtype=float)
    numeric_prep = prep.named_transformers_["numeric"]
    check(
        f"{model_id(family, subset)}_training_only_imputation",
        np.array_equal(
            numeric_prep.named_steps["impute"].statistics_,
            train[numeric].median().to_numpy(),
        ),
    )
    if family == "Ridge":
        check(
            f"{model_id(family, subset)}_training_only_scaler",
            numeric_prep.named_steps["scale"].n_samples_seen_ == len(train),
        )
    if "R" in subset:
        check(
            f"{model_id(family, subset)}_training_only_categories",
            set(prep.named_transformers_["area"].named_steps["onehot"].categories_[0])
            == set(train.area_id.unique()),
        )
    return prep, transformed


def load_model(name, family):
    with (HERE / "models" / f"{name}_preprocessor.pkl").open("rb") as stream:
        prep = pickle.load(stream)
    if family == "Ridge":
        with (HERE / "models" / f"{name}_model.pkl").open("rb") as stream:
            model = pickle.load(stream)
    else:
        model = lgb.Booster(
            model_str=(HERE / "models" / f"{name}_model.txt").read_text(
                encoding="utf-8"
            )
        )
    return prep, model


def predict(model, x, family):
    return np.asarray(
        (
            model.predict(x, num_iteration=595, num_threads=1)
            if family == "LightGBM"
            else model.predict(x)
        ),
        dtype=float,
    )


def fit_one(train, validation, family, subset, params):
    name = model_id(family, subset)
    started = time.perf_counter()
    print(f"START {name}: {features(subset)}", flush=True)
    prep, x = fit_preprocessor(train, subset, family)
    xv = np.asarray(prep.transform(validation[features(subset)]), dtype=float)
    check(name + "_finite_inputs", np.isfinite(x).all() and np.isfinite(xv).all())
    fit_started = time.perf_counter()
    if family == "Ridge":
        model = Ridge(
            alpha=0.01, fit_intercept=True, solver="cholesky", random_state=42
        )
        model.fit(x, train.y_minutes.to_numpy())
        with (HERE / "models" / f"{name}_model.pkl").open("wb") as stream:
            pickle.dump(model, stream)
    else:
        ds = lgb.Dataset(
            x,
            label=train.y_minutes.to_numpy(),
            feature_name=prep.get_feature_names_out().tolist(),
            params=params,
        )
        model = lgb.train(dict(params), ds, num_boost_round=595)
        check(
            name + "_595_rounds_no_early_stopping",
            model.current_iteration() == 595 and model.best_iteration == 0,
        )
        (HERE / "models" / f"{name}_model.txt").write_text(
            model.model_to_string(num_iteration=595), encoding="utf-8"
        )
    fit_seconds = time.perf_counter() - fit_started
    raw = predict(model, xv, family)
    with (HERE / "models" / f"{name}_preprocessor.pkl").open("wb") as stream:
        pickle.dump(prep, stream)
    restored_prep, restored_model = load_model(name, family)
    restored_x = np.asarray(
        restored_prep.transform(validation[features(subset)]), dtype=float
    )
    restored = predict(restored_model, restored_x, family)
    check(
        name + "_saved_model_exact_roundtrip",
        np.array_equal(raw, restored) and np.array_equal(xv, restored_x),
    )
    scores = evaluate_methods(
        validation.y_minutes,
        {name: pd.Series(raw, index=validation.index)},
        rules={name: "nonnegative"},
        sample_name="validation",
    )
    row = scores.reset_index().iloc[0].to_dict()
    row.update(
        {
            "family": family,
            "subset": subset or "none",
            "features": features(subset),
            "fit_seconds": fit_seconds,
            "elapsed_seconds": time.perf_counter() - started,
        }
    )
    print(
        f"DONE {name}: MAE={row['mae_minutes']:.12f}; fit={fit_seconds:.2f}s",
        flush=True,
    )
    return raw, row


def endpoint_gate(validation, predictions):
    original = pd.read_csv(
        RUN / "data/processed/model_selection/selected_validation_predictions.csv.gz"
    ).set_index("order_id")
    extra = pd.read_csv(
        RUN / "data/processed/supplementary/validation_predictions.csv.gz"
    ).set_index("order_id")
    check(
        "endpoint_reference_ids_exact",
        original.index.equals(validation.index)
        and extra.index.equals(validation.index),
    )
    refs = {
        "Ridge_D": (original, "M1"),
        "Ridge_D_TRA": (original, "M3"),
        "LightGBM_D": (extra, "D_fixed_M4"),
        "LightGBM_D_TRA": (original, "M4"),
    }
    records = []
    for name, (frame, method) in refs.items():
        difference = np.abs(
            predictions[name] - frame[method + "_raw_minutes"].to_numpy()
        )
        max_difference = float(difference.max())
        check(
            name + "_anchor_reproduction",
            max_difference <= 1e-10,
            {"max_abs_prediction_difference_minutes": max_difference},
        )
        records.append(
            {
                "method": name,
                "reference_method": method,
                "max_abs_prediction_difference_minutes": max_difference,
                "predictions_exact_after_csv_round_trip": bool(
                    np.array_equal(
                        predictions[name], frame[method + "_raw_minutes"].to_numpy()
                    )
                ),
                "passed_tolerance_1e_10": True,
            }
        )
    csv(HERE / "results/endpoint_reproduction.csv", pd.DataFrame(records))


def save_predictions(split, data, predictions):
    names = sorted(predictions)
    np.savez_compressed(
        HERE / "predictions" / f"{split}_raw_predictions.npz",
        methods=np.array(names),
        raw=np.column_stack([predictions[name] for name in names]),
    )
    csv(
        HERE / "predictions" / f"{split}_orders.csv.gz",
        data.reset_index()[
            ["order_id", "courier_id", "grab_date_local", "split", "y_minutes"]
        ],
    )


def score_scope(data, predictions, scope, family_lookup):
    scores = evaluate_methods(
        data.y_minutes,
        {
            name: pd.Series(value, index=data.index)
            for name, value in predictions.items()
        },
        rules={name: "nonnegative" for name in predictions},
        sample_name=scope,
    ).reset_index()
    scores["scope"] = scope
    scores["family"] = scores.method.map({k: v[0] for k, v in family_lookup.items()})
    scores["subset"] = scores.method.map(
        {k: v[1] or "none" for k, v in family_lookup.items()}
    )
    return scores


def fit():
    if HERE.exists() and any(HERE.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {HERE}. Use a new output directory."
        )
    started = time.perf_counter()
    for directory in ["models", "results", "predictions", "figures"]:
        (HERE / directory).mkdir(parents=True, exist_ok=True)
    write_json(HERE / "protected_before.json", protected_snapshot())
    configs = read_json(RUN / "results/model_selection/selected_configs.json")
    params = json.loads(configs["M4"]["parameters_json"])
    if configs["M4"]["best_iteration"] != 595 or any(
        configs[name]["alpha"] != 0.01 for name in ["M1", "M3"]
    ):
        raise ValueError(
            "This paper ablation requires M4 at 595 rounds and Ridge alpha=0.01."
        )
    protocol = {
        "created_utc": now(),
        "status": "frozen_before_experiment",
        "input_file": str(DATA.relative_to(RUN)),
        "input_sha256": sha(DATA),
        "main_code_sha256": sha(ROOT / "code/common/metrics.py"),
        "runner_sha256": sha(Path(__file__)),
        "feature_groups": GROUPS,
        "distance_features": DISTANCE,
        "subsets": SUBSETS,
        "families": ["Ridge", "LightGBM"],
        "ridge": {
            "alpha": 0.01,
            "fit_intercept": True,
            "solver": "cholesky",
            "random_state": 42,
        },
        "lightgbm_params": params,
        "lightgbm_rounds": 595,
        "seed": 42,
        "threads": 1,
        "fit_sample": "original training orders only; no validation in fitting or early stopping",
        "expected_rows": {"train": 262061, "validation": 143717, "test": 139779},
        "bootstrap": {
            "repetitions": 2000,
            "seed": 20261203,
            "unit": "courier_id",
            "paired_across_all_models": True,
            "interval": "pointwise percentile 95%; exploratory, no multiplicity-adjusted claims",
            "scopes": SCOPES,
        },
        "contribution": "group Shapley of negative order-weighted MAE, exact over all six addition orders; predictive not causal",
        "test_status": "previously reported test set; post-hoc supplementary analysis, not new independent validation",
        "tuning": False,
        "early_stopping": False,
        "protocol_changes_based_on_test": False,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "lightgbm": lgb.__version__,
            "psutil": psutil.__version__,
        },
        "system": {
            "os": platform.platform(),
            "processor": platform.processor(),
            "python_executable": sys.executable,
        },
    }
    write_json(HERE / "protocol.json", protocol)
    check(
        "dependencies_match_original",
        protocol["versions"]
        == read_json(RUN / "results/model_selection/run_manifest.json")["versions"],
    )
    check(
        "prepared_data_matches_original_manifest",
        protocol["input_sha256"]
        == read_json(RUN / "results/preparation_manifest.json")["prepared_sha256"],
    )
    check(
        "metric_source_matches_original",
        protocol["main_code_sha256"]
        == read_json(RUN / "results/model_selection/run_manifest.json")[
            "metric_source_sha256"
        ],
    )
    data = load_split(["train", "validation"])
    train = data.loc[data.split.eq("train")].copy()
    validation = data.loc[data.split.eq("validation")].copy()
    check("train_validation_counts", len(train) == 262061 and len(validation) == 143717)
    check("train_validation_disjoint", train.index.intersection(validation.index).empty)
    predictions, records = {}, []
    all_specs = [
        (family, subset) for family in ["Ridge", "LightGBM"] for subset in SUBSETS
    ]
    order = ENDPOINTS + [spec for spec in all_specs if spec not in ENDPOINTS]
    for index, (family, subset) in enumerate(order):
        raw, row = fit_one(train, validation, family, subset, params)
        predictions[model_id(family, subset)] = raw
        records.append(row)
        csv(
            HERE / "results/fit_validation_metrics.csv",
            pd.DataFrame(
                [{k: v for k, v in row.items() if k != "features"} for row in records]
            ),
        )
        write_json(HERE / "training_runs.json", records)
        if index == 3:
            endpoint_gate(validation, predictions)
            print(
                "All four anchors reproduced; proceeding with the remaining twelve fits.",
                flush=True,
            )
    save_predictions("validation", validation, predictions)
    lookup = {model_id(f, s): (f, s) for f, s in all_specs}
    scores = [score_scope(validation, predictions, "validation", lookup)]
    for date in sorted(validation.grab_date_local.unique()):
        mask = validation.grab_date_local.eq(date).to_numpy()
        scores.append(
            score_scope(
                validation.loc[mask],
                {k: v[mask] for k, v in predictions.items()},
                "validation_" + date,
                lookup,
            )
        )
    csv(HERE / "results/validation_metrics.csv", pd.concat(scores, ignore_index=True))
    verify_protected()
    write_json(
        HERE / "fit_manifest.json",
        {
            "status": "complete",
            "completed_utc": now(),
            "model_fits": 16,
            "test_rows_loaded": 0,
            "elapsed_seconds": time.perf_counter() - started,
            "peak_working_set_mib": peak_memory_mib(),
            "protocol_sha256": sha(HERE / "protocol.json"),
            "model_hashes": {
                p.name: sha(p) for p in sorted((HERE / "models").iterdir())
            },
        },
    )
    print("FIT COMPLETE. No test rows have been loaded.", flush=True)


def evaluate():
    if (HERE / "evaluation_lock.json").exists():
        raise FileExistsError(
            "Test evaluation already initialized; do not re-open the test set automatically."
        )
    fit_record = read_json(HERE / "fit_manifest.json")
    check(
        "fit_complete_before_test",
        fit_record["status"] == "complete" and fit_record["model_fits"] == 16,
    )
    check(
        "protocol_unchanged_before_test",
        fit_record["protocol_sha256"] == sha(HERE / "protocol.json"),
    )
    check(
        "model_artifacts_frozen_before_test",
        fit_record["model_hashes"]
        == {p.name: sha(p) for p in sorted((HERE / "models").iterdir())},
    )
    write_json(
        HERE / "evaluation_lock.json",
        {
            "created_utc": now(),
            "protocol_sha256": sha(HERE / "protocol.json"),
            "model_hashes": fit_record["model_hashes"],
            "complete_evaluation_matrix": "all 16 fixed models on pooled and both individual test dates",
            "post_hoc": True,
            "new_fits_permitted": False,
        },
    )
    started = time.perf_counter()
    test = load_split(["test"])
    check("test_count", len(test) == 139779)
    predictions, lookup = {}, {}
    for family in ["Ridge", "LightGBM"]:
        for subset in SUBSETS:
            name = model_id(family, subset)
            prep, model = load_model(name, family)
            raw = predict(
                model,
                np.asarray(prep.transform(test[features(subset)]), dtype=float),
                family,
            )
            check(name + "_test_predictions_finite", np.isfinite(raw).all())
            predictions[name], lookup[name] = raw, (family, subset)
            print("TEST scored", name, flush=True)
    original = pd.read_csv(
        RUN / "data/processed/test/test_predictions.csv.gz"
    ).set_index("order_id")
    check("test_reference_order_ids_exact", original.index.equals(test.index))
    for name, reference in [
        ("Ridge_D", "M1"),
        ("Ridge_D_TRA", "M3"),
        ("LightGBM_D", "D_fixed_M4"),
        ("LightGBM_D_TRA", "M4"),
    ]:
        err = float(
            np.max(
                np.abs(
                    predictions[name] - original[reference + "_raw_minutes"].to_numpy()
                )
            )
        )
        check(
            name + "_test_anchor_reproduction",
            err <= 1e-10,
            {"max_abs_prediction_difference_minutes": err},
        )
    save_predictions("test", test, predictions)
    scores = [score_scope(test, predictions, "test", lookup)]
    for date in sorted(test.grab_date_local.unique()):
        mask = test.grab_date_local.eq(date).to_numpy()
        scores.append(
            score_scope(
                test.loc[mask],
                {k: v[mask] for k, v in predictions.items()},
                "test_" + date,
                lookup,
            )
        )
    csv(HERE / "results/test_metrics.csv", pd.concat(scores, ignore_index=True))
    verify_protected()
    write_json(
        HERE / "evaluation_manifest.json",
        {
            "status": "complete",
            "completed_utc": now(),
            "test_model_evaluations": 16,
            "new_fits": 0,
            "test_rows": len(test),
            "elapsed_seconds": time.perf_counter() - started,
            "model_artifacts_unchanged": fit_record["model_hashes"]
            == {p.name: sha(p) for p in sorted((HERE / "models").iterdir())},
        },
    )
    print("TEST EVALUATION COMPLETE; no models selected or refitted.", flush=True)


def canonical(groups):
    return "".join(group for group in GROUPS if group in groups)


def contrast_definitions(methods):
    columns = {name: i for i, name in enumerate(methods)}
    definitions, coefficients = [], []
    for family in ["Ridge", "LightGBM"]:

        def add(kind, group, terms):
            weights = np.zeros(len(methods), dtype=float)
            for subset, weight in terms.items():
                weights[columns[model_id(family, subset)]] += weight
            definitions.append({"family": family, "kind": kind, "context_group": group})
            coefficients.append(weights)

        add("total_context", "TRA", {"": 1, "TRA": -1})
        for group in GROUPS:
            add("standalone", group, {"": 1, group: -1})
            others = canonical(set(GROUPS) - {group})
            add("leave_one_out", group, {others: 1, "TRA": -1})
            terms = {}
            for permutation in itertools.permutations(GROUPS):
                preceding = set()
                for player in permutation:
                    if player == group:
                        before, after = canonical(preceding), canonical(
                            preceding | {group}
                        )
                        terms[before] = terms.get(before, 0) + 1 / 6
                        terms[after] = terms.get(after, 0) - 1 / 6
                        break
                    preceding.add(player)
            add("shapley", group, terms)
        for a, b in itertools.combinations(GROUPS, 2):
            # Joint gain minus the sum of the two separate gains, conditional on D.
            add("pair_interaction", a + b, {"": -1, a: 1, b: 1, canonical({a, b}): -1})
    matrix = np.asarray(coefficients).T
    for family in ["Ridge", "LightGBM"]:
        ids = [
            i
            for i, d in enumerate(definitions)
            if d["family"] == family and d["kind"] == "shapley"
        ]
        total = next(
            i
            for i, d in enumerate(definitions)
            if d["family"] == family and d["kind"] == "total_context"
        )
        assert np.allclose(
            matrix[:, ids].sum(axis=1), matrix[:, total], atol=1e-15, rtol=0
        )
    return definitions, matrix


def cluster_aggregate(losses, clusters):
    codes, unique = pd.factorize(clusters, sort=True)
    assert np.all(codes >= 0)
    sums = np.zeros((len(unique), losses.shape[1]))
    np.add.at(sums, codes, losses)
    counts = np.bincount(codes, minlength=len(unique)).astype(float)
    assert np.isclose(sums.sum(), losses.sum(), rtol=1e-13)
    return sums, counts


def paired_bootstrap(sums, counts, seed, repetitions):
    rng = np.random.default_rng(seed)
    clusters = len(counts)
    if clusters < 2:
        raise ValueError("At least two courier clusters are required.")
    probabilities = np.full(clusters, 1 / clusters)
    result = np.empty((repetitions, sums.shape[1]))
    for start in range(0, repetitions, 64):
        stop = min(start + 64, repetitions)
        weights = rng.multinomial(clusters, probabilities, size=stop - start)
        denominator = weights @ counts
        assert np.all(denominator > 0)
        # Ratio estimator retains the order-weighted MAE under whole-courier sampling.
        result[start:stop] = (weights @ sums) / denominator[:, None]
    assert np.isfinite(result).all()
    return result


def self_check():
    # Unequal courier sizes distinguish the required ratio estimator from a
    # mean of courier means; paired identical methods must have zero difference.
    x = np.array([[1.0, 1.0], [3.0, 3.0], [8.0, 8.0]])
    s, n = cluster_aggregate(x, pd.Series(["a", "a", "b"]))
    assert np.array_equal(n, [2.0, 1.0])
    assert np.array_equal(s, [[4.0, 4.0], [8.0, 8.0]])
    draws = paired_bootstrap(s, n, 42, 128)
    assert np.array_equal(draws[:, 0], draws[:, 1])
    assert np.all(np.isin(draws[:, 0], [2.0, 4.0, 8.0]))
    methods = sorted(model_id(f, sub) for f in ["Ridge", "LightGBM"] for sub in SUBSETS)
    definitions, coefficients = contrast_definitions(methods)
    synthetic = np.array(
        [
            10 - sum({"T": 1, "R": 2, "A": 3}[g] for g in sub)
            for name in methods
            for sub in [name.split("_", 2)[2] if name.count("_") == 2 else ""]
        ]
    )
    values = synthetic @ coefficients
    for definition, value in zip(definitions, values):
        if definition["kind"] in ["standalone", "leave_one_out", "shapley"]:
            assert np.isclose(
                value, {"T": 1, "R": 2, "A": 3}[definition["context_group"]]
            )
        if definition["kind"] == "pair_interaction":
            assert abs(value) < 1e-12
    check("bootstrap_pairing_ratio_and_shapley_algebra_self_checks", True)


def analyze():
    if (HERE / "analysis_manifest.json").exists():
        raise FileExistsError("Analysis already complete; do not overwrite outputs.")
    started = time.perf_counter()
    self_check()
    check(
        "test_evaluation_completed_before_analysis",
        read_json(HERE / "evaluation_manifest.json")["status"] == "complete",
    )
    protocol = read_json(HERE / "protocol.json")
    frames = [
        pd.read_csv(HERE / "results" / f"{split}_metrics.csv")
        for split in ["validation", "test"]
    ]
    all_metrics = pd.concat(frames, ignore_index=True)
    csv(HERE / "results/all_metrics.csv", all_metrics)
    contribution_records, metric_records, cluster_records = [], [], []
    saved_draws = {}
    for split in ["validation", "test"]:
        orders = pd.read_csv(
            HERE / "predictions" / f"{split}_orders.csv.gz", dtype={"courier_id": str}
        )
        archive = np.load(
            HERE / "predictions" / f"{split}_raw_predictions.npz", allow_pickle=False
        )
        methods = archive["methods"].tolist()
        raw = archive["raw"]
        assert raw.shape == (len(orders), 16) and np.isfinite(raw).all()
        predictions = np.maximum(raw, 0)
        losses = np.abs(predictions - orders.y_minutes.to_numpy()[:, None])
        definitions, coefficients = contrast_definitions(methods)
        scopes = [(split, np.ones(len(orders), dtype=bool))]
        scopes.extend(
            (split + "_" + date, orders.grab_date_local.eq(date).to_numpy())
            for date in sorted(orders.grab_date_local.unique())
        )
        for scope, mask in scopes:
            sums, counts = cluster_aggregate(
                losses[mask], orders.loc[mask, "courier_id"]
            )
            point = losses[mask].mean(axis=0)
            check(
                scope + "_cluster_reconstructed_mae",
                np.allclose(sums.sum(axis=0) / counts.sum(), point, atol=1e-12, rtol=0),
            )
            metric_lookup = all_metrics.loc[all_metrics.scope.eq(scope)].set_index(
                "method"
            )
            check(
                scope + "_raw_predictions_match_recorded_mae",
                np.allclose(
                    point, metric_lookup.loc[methods, "mae_minutes"], atol=1e-12, rtol=0
                ),
            )
            seed = protocol["bootstrap"]["seed"] + SCOPES.index(scope)
            draws = paired_bootstrap(
                sums, counts, seed, protocol["bootstrap"]["repetitions"]
            )
            saved_draws[scope] = draws
            saved_draws[scope + "_methods"] = np.array(methods)
            distribution = 60 * (draws @ coefficients)
            estimates = 60 * (point @ coefficients)
            lower, upper = np.quantile(distribution, [0.025, 0.975], axis=0)
            for i, definition in enumerate(definitions):
                contribution_records.append(
                    {
                        **definition,
                        "scope": scope,
                        "n_orders": int(mask.sum()),
                        "n_couriers": len(counts),
                        "gain_seconds": float(estimates[i]),
                        "ci95_low_seconds": float(lower[i]),
                        "ci95_high_seconds": float(upper[i]),
                        "ci_excludes_zero": bool(lower[i] > 0 or upper[i] < 0),
                        "bootstrap_repetitions": len(draws),
                        "bootstrap_seed": seed,
                        "interval_scope": "pointwise exploratory; fixed fitted models and observed dates",
                    }
                )
            for i, method in enumerate(methods):
                ci = np.quantile(draws[:, i], [0.025, 0.975])
                metric_records.append(
                    {
                        "method": method,
                        "scope": scope,
                        "mae_minutes": float(point[i]),
                        "ci95_low_minutes": float(ci[0]),
                        "ci95_high_minutes": float(ci[1]),
                        "n_orders": int(mask.sum()),
                        "n_couriers": len(counts),
                    }
                )
            for family in ["Ridge", "LightGBM"]:
                ids = [
                    i
                    for i, d in enumerate(definitions)
                    if d["family"] == family and d["kind"] == "shapley"
                ]
                total = next(
                    i
                    for i, d in enumerate(definitions)
                    if d["family"] == family and d["kind"] == "total_context"
                )
                check(
                    scope + "_" + family + "_shapley_efficiency_all_bootstrap_draws",
                    np.allclose(
                        distribution[:, ids].sum(axis=1),
                        distribution[:, total],
                        atol=1e-10,
                        rtol=0,
                    ),
                )
            cluster_records.append(
                {
                    "scope": scope,
                    "orders": int(mask.sum()),
                    "couriers": len(counts),
                    "median_orders_per_courier": float(np.median(counts)),
                    "max_orders_per_courier": int(counts.max()),
                    "bootstrap_seed": seed,
                }
            )
            print(
                f"BOOTSTRAP {scope}: {int(mask.sum())} orders, {len(counts)} couriers, 2000 paired replicates",
                flush=True,
            )
    contributions = pd.DataFrame(contribution_records)
    csv(HERE / "results/context_contributions.csv", contributions)
    csv(HERE / "results/mae_intervals.csv", pd.DataFrame(metric_records))
    csv(HERE / "results/courier_cluster_summary.csv", pd.DataFrame(cluster_records))
    np.savez_compressed(HERE / "results/bootstrap_mae_draws.npz", **saved_draws)
    # Include every result, including negative gains and intervals spanning zero.
    for kind in [
        "standalone",
        "leave_one_out",
        "shapley",
        "total_context",
        "pair_interaction",
    ]:
        csv(
            HERE / "results" / (kind + ".csv"),
            contributions.loc[contributions.kind.eq(kind)].copy(),
        )
    direction_rows = []
    for (family, kind, group), frame in contributions.groupby(
        ["family", "kind", "context_group"]
    ):
        values = frame.set_index("scope").gain_seconds
        direction_rows.append(
            {
                "family": family,
                "kind": kind,
                "context_group": group,
                **{scope: float(values[scope]) for scope in SCOPES},
                "validation_daily_signs_agree_with_pooled": all(
                    np.sign(values[scope]) == np.sign(values["validation"])
                    for scope in SCOPES
                    if scope.startswith("validation_")
                ),
                "test_daily_signs_agree_with_pooled": all(
                    np.sign(values[scope]) == np.sign(values["test"])
                    for scope in SCOPES
                    if scope.startswith("test_")
                ),
            }
        )
    csv(HERE / "results/direction_consistency.csv", pd.DataFrame(direction_rows))
    make_figures(contributions, all_metrics)
    export_tables(contributions, all_metrics)
    verify_protected()
    write_json(
        HERE / "analysis_manifest.json",
        {
            "status": "complete",
            "completed_utc": now(),
            "elapsed_seconds": time.perf_counter() - started,
            "scopes": SCOPES,
            "bootstrap_repetitions_per_scope": 2000,
            "new_model_fits": 0,
            "primary_contrast_rows": len(contributions),
            "intervals": "paired courier-cluster percentile; pointwise and exploratory",
            "no_post_test_model_changes": True,
            "all_checks_passed": all(
                r["passed"] for r in read_json(HERE / "checks.json")
            ),
        },
    )
    print("ANALYSIS COMPLETE", flush=True)


def make_figures(contributions, metrics):
    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42})
    colors = {"Ridge": "#2166ac", "LightGBM": "#d95f02"}
    labels = {"T": "Acceptance time", "R": "Delivery area", "A": "Order age"}
    kinds = [
        ("standalone", "Added to distances alone"),
        ("leave_one_out", "Lost when removed from full context"),
        ("shapley", "Average over addition sequences"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.0), sharey=True)
    for row, scope in enumerate(["validation", "test"]):
        for column, (kind, title) in enumerate(kinds):
            ax = axes[row, column]
            for family, offset in [("Ridge", -0.12), ("LightGBM", 0.12)]:
                selected = (
                    contributions.loc[
                        contributions.scope.eq(scope)
                        & contributions.kind.eq(kind)
                        & contributions.family.eq(family)
                    ]
                    .set_index("context_group")
                    .loc[list(GROUPS)]
                )
                points = selected.gain_seconds.to_numpy()
                errors = np.vstack(
                    [
                        points - selected.ci95_low_seconds.to_numpy(),
                        selected.ci95_high_seconds.to_numpy() - points,
                    ]
                )
                ax.errorbar(
                    points,
                    np.arange(3) + offset,
                    xerr=np.maximum(errors, 0),
                    fmt="o",
                    capsize=3,
                    color=colors[family],
                    label=family,
                )
            ax.axvline(0, color="#555555", lw=0.8)
            ax.set_yticks(np.arange(3), [labels[g] for g in GROUPS])
            ax.set_xlabel("MAE reduction (seconds)")
            ax.set_title(scope.capitalize() + ": " + title, fontsize=10)
            ax.grid(axis="x", alpha=0.2)
    axes[0, 0].invert_yaxis()
    axes[0, 0].legend(loc="best")
    fig.suptitle("Context ablation with fixed model settings", fontsize=14)
    fig.text(
        0.5,
        0.015,
        "Points: order-weighted gains. Bars: paired courier-cluster 95% pointwise intervals (2,000 replicates).\nExploratory supplementary analysis; test dates were previously examined. Positive values indicate prediction gains.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.075, 1, 0.95))
    fig.savefig(HERE / "figures/context_contributions.png", dpi=220)
    fig.savefig(HERE / "figures/context_contributions.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, scope in zip(axes, ["validation", "test"]):
        for family in ["Ridge", "LightGBM"]:
            rows = (
                metrics.loc[metrics.scope.eq(scope) & metrics.family.eq(family)]
                .set_index("subset")
                .loc[[s or "none" for s in SUBSETS]]
            )
            ax.plot(
                range(8), rows.mae_minutes, "o-", color=colors[family], label=family
            )
        ax.set_xticks(
            range(8), ["D" + ("+" + s if s else "") for s in SUBSETS], rotation=35
        )
        ax.set_title(scope.capitalize())
        ax.grid(axis="y", alpha=0.2)
        ax.set_xlabel("Feature combination")
    axes[0].set_ylabel("MAE (minutes)")
    axes[0].legend()
    fig.suptitle("All eight input combinations under fixed configurations")
    fig.tight_layout()
    fig.savefig(HERE / "figures/all_models_mae.png", dpi=220)
    fig.savefig(HERE / "figures/all_models_mae.pdf")
    plt.close(fig)


def peak_memory_mib():
    memory = psutil.Process().memory_info()
    return getattr(memory, "peak_wset", memory.rss) / 2**20


def export_tables(contributions, metrics):
    """Derive display tables from full-precision estimates, including Table D1."""
    labels = {"T": "Acceptance time", "R": "Delivery area", "A": "Order age"}
    test = contributions.loc[contributions.scope.eq("test")].set_index(
        ["family", "kind", "context_group"]
    )

    def interval(family, kind, group, precision=2):
        row = test.loc[(family, kind, group)]
        return (
            f"{row.gain_seconds:.{precision}f} "
            f"[{row.ci95_low_seconds:.{precision}f}, "
            f"{row.ci95_high_seconds:.{precision}f}]"
        )

    rows = []
    for family in ["Ridge", "LightGBM"]:
        for group, label in labels.items():
            precision = 3 if family == "Ridge" and group == "A" else 2
            rows.append(
                {
                    "Model": family,
                    "Context group": label,
                    "Removal loss (s)": interval(
                        family, "leave_one_out", group, precision
                    ),
                    "Average marginal contribution (s)": interval(
                        family, "shapley", group
                    ),
                }
            )
    csv(HERE / "results/table_d1.csv", pd.DataFrame(rows))
    model_rows = []
    for subset in SUBSETS:
        row = {"Inputs": "D" + ("+" + subset if subset else "")}
        for family in ["Ridge", "LightGBM"]:
            for scope in ["validation", "test"]:
                selected = metrics.loc[
                    metrics.family.eq(family)
                    & metrics.scope.eq(scope)
                    & metrics.subset.eq(subset or "none")
                ]
                if len(selected) != 1:
                    raise ValueError(
                        f"Expected one metric row: {family}/{scope}/{subset}"
                    )
                row[f"{family} {scope} MAE (min)"] = (
                    f"{selected.iloc[0].mae_minutes:.6f}"
                )
        model_rows.append(row)
    csv(HERE / "results/all_models_readable.csv", pd.DataFrame(model_rows))


def main():
    global RUN, HERE, DATA
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=ROOT,
        help="Completed main run containing data/processed and results.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="New destination; default: <run-dir>/results/context_ablation.",
    )
    parser.add_argument(
        "--stage",
        choices=["all", "fit", "evaluate", "analyze"],
        default="all",
        help="Run all scientific stages or one stage against its saved artifacts.",
    )
    args = parser.parse_args()
    RUN = args.run_dir.resolve()
    HERE = (args.output_dir or RUN / "results/context_ablation").resolve()
    DATA = RUN / "data/processed/prepared_orders.csv.gz"
    missing = [str(path) for path in required_inputs() if not path.is_file()]
    if missing:
        parser.error(
            "Complete stages 02 through 07 first. Missing inputs: " + ", ".join(missing)
        )
    stages = {"fit": fit, "evaluate": evaluate, "analyze": analyze}
    selected = stages if args.stage == "all" else [args.stage]
    print(f"Context ablation output: {HERE}", flush=True)
    for name in selected:
        print(f"Running {name}", flush=True)
        stages[name]()
    print(f'Complete. Summary tables: {HERE / "results"}', flush=True)


if __name__ == "__main__":
    main()
