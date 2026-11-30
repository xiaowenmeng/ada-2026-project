"""Clean delivery records, construct features, and split by acceptance date.

OpenAI Codex assisted with implementation.
"""

from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from common.data_preparation import (
    EARTH_RADIUS_KM,
    FEATURE_GROUPS,
    assign_split,
    coordinate_degrees,
    duration_minutes,
    haversine_km,
    local_time,
    prior_dispatch,
)


def main():
    started = time.perf_counter()
    source = ROOT / "data/raw/all_waybill_info_meituan_0322.csv"
    output = ROOT / "data/processed"
    results = ROOT / "results"
    results.mkdir(parents=True, exist_ok=True)
    if (output / "prepared_orders.csv.gz").exists():
        raise FileExistsError(
            "Existing prepared output retained. Review it before a rerun; no overwrite performed."
        )
    with source.open("rb") as f:
        original_hash = hashlib.file_digest(f, "sha256").hexdigest()
    raw = pd.read_csv(source)
    # Retain the original blank export column under its pandas name; not an input.
    data = raw.copy()
    reasons = pd.Series("retained", index=raw.index, dtype="string")
    flow, checks = [], []

    def check(name, condition, detail=""):
        ok = bool(condition)
        checks.append({"check": name, "passed": ok, "detail": detail})
        if not ok:
            results.mkdir(exist_ok=True)
            pd.DataFrame(checks).to_csv(
                results / "preparation_checks.csv", index=False, encoding="utf-8-sig"
            )
            raise ValueError(
                f"Preparation stopped: {name}. No new sample rule applied; inspect aggregate checks."
            )

    def exclude(reason, mask):
        nonlocal data
        mask = mask.reindex(data.index).fillna(False)
        before = len(data)
        reasons.loc[data.index[mask]] = reason
        data = data.loc[~mask].copy()
        flow.append(
            {
                "step": len(flow) + 1,
                "reason": reason,
                "before": before,
                "excluded": int(mask.sum()),
                "remaining": len(data),
            }
        )

    # Meaningful invariant checks with small synthetic counterexamples.
    midnight = pd.Series(
        pd.to_datetime(["2022-10-20 23:55", "2022-10-21 00:15"]).tz_localize(
            "Asia/Shanghai"
        )
    )
    check(
        "cross_midnight_20_minutes",
        (midnight.iloc[1] - midnight.iloc[0]).total_seconds() / 60 == 20,
    )
    seconds = midnight.astype("int64") // 10**9
    check(
        "unix_seconds_duration_no_timezone_shift",
        duration_minutes(seconds.iloc[0], seconds.iloc[1]) == 20,
    )
    check(
        "split_boundaries_local_midnight",
        assign_split(midnight).tolist() == ["train", "validation"],
    )
    one_degree = float(haversine_km(0, 0, 0, 1))
    check(
        "distance_kilometers_one_equatorial_degree",
        np.isclose(one_degree, EARTH_RADIUS_KM * np.pi / 180),
        "Analytic 1 degree at equator; radius 6371.0088 km.",
    )
    check("distance_same_point_zero", float(haversine_km(30, 120, 30, 120)) == 0)
    check(
        "distance_endpoint_symmetry",
        np.isclose(haversine_km(30, 120, 31, 121), haversine_km(31, 121, 30, 120)),
    )
    la, lo = coordinate_degrees(
        pd.Series([30000000, 0, 91000000]), pd.Series([120000000, 120000000, 120000000])
    )
    check(
        "coordinate_scale_and_invalid_to_missing",
        la.iloc[0] == 30 and lo.iloc[0] == 120 and la.iloc[1:].isna().all(),
    )
    base = 1666000000
    ev = pd.DataFrame(
        {
            "order_id": [1, 2, 2, 3, 3, 4, 4],
            "waybill_id": [10, 20, 21, 30, 31, 40, 41],
            "dispatch_time": [base, base, base + 10, base, base + 9, base, 0],
        }
    )
    qu = pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4],
            "waybill_id": [10, 20, 30, 40],
            "grab_time": [base + 10] * 4,
        }
    )
    flags = prior_dispatch(ev, qu)
    check(
        "prior_self_excluded_equal_grab_excluded_other_earlier_included",
        flags.iloc[:3].tolist() == [0, 0, 1],
    )
    check("unknown_dispatch_not_assumed_no_history", pd.isna(flags.iloc[3]))

    business_cols = [c for c in data if not c.startswith("Unnamed:")]
    exclude("exact_duplicate_business_row", data.duplicated(subset=business_cols))
    check(
        "waybill_unique_after_exact_duplicates", not data.waybill_id.duplicated().any()
    )
    check("identifiers_present", data[["order_id", "waybill_id"]].notna().all().all())
    exclude("unknown_prebook_flag", ~data.is_prebook.isin([0, 1]))
    exclude("prebook", data.is_prebook.eq(1))
    # All nonprebook attempts remain available here, including unaccepted ones.
    history = data[["order_id", "waybill_id", "dispatch_time"]].copy()
    history_flags = prior_dispatch(
        history, data[["order_id", "waybill_id", "grab_time"]]
    )
    data["had_prior_dispatch"] = history_flags
    exclude("unknown_acceptance_flag", ~data.is_courier_grabbed.isin([0, 1]))
    exclude("not_accepted", data.is_courier_grabbed.eq(0))
    check("at_most_one_accepted_per_order", not data.order_id.duplicated().any())
    grab = local_time(data.grab_time)
    arrive = local_time(data.arrive_time)
    exclude("invalid_grab_or_arrive", grab.isna() | arrive.isna())
    exclude("arrive_not_after_grab", data.arrive_time.le(data.grab_time))
    # Unexpected chronological conflicts stop the stage, rather than silently filtering.
    events = [
        "platform_order_time",
        "order_push_time",
        "dispatch_time",
        "grab_time",
        "fetch_time",
        "arrive_time",
    ]
    for i, left in enumerate(events):
        for right in events[i + 1 :]:
            valid_pair = (
                local_time(data[left]).notna() & local_time(data[right]).notna()
            )
            conflicts = int((valid_pair & data[right].lt(data[left])).sum())
            check(
                f"chronology_{left}_to_{right}",
                conflicts == 0,
                f"Conflicts={conflicts}; no extra sample deletion.",
            )
    grab = local_time(data.grab_time)
    arrive = local_time(data.arrive_time)
    data["grab_datetime_local"] = grab
    data["arrive_datetime_local"] = arrive
    data["grab_date_local"] = grab.dt.strftime("%Y-%m-%d")
    data["split"] = assign_split(grab)
    outside_counts = (
        data.loc[data.split.eq("outside_window")].groupby("grab_date_local").size()
    )
    exclude("grab_outside_2022_10_17_to_24", data.split.eq("outside_window"))
    cutoff_masks = {
        "train_label_not_available_before_2022_10_21": data.split.eq("train")
        & data.arrive_datetime_local.ge(pd.Timestamp("2022-10-21", tz="Asia/Shanghai")),
        "validation_label_not_available_before_2022_10_23": data.split.eq("validation")
        & data.arrive_datetime_local.ge(pd.Timestamp("2022-10-23", tz="Asia/Shanghai")),
    }
    cutoff_rows = []
    for reason, mask in cutoff_masks.items():
        rejected = data.loc[mask.reindex(data.index).fillna(False)].copy()
        rejected["grab_hour_local"] = rejected.grab_datetime_local.dt.hour
        rejected["arrive_date_local"] = rejected.arrive_datetime_local.dt.strftime(
            "%Y-%m-%d"
        )
        for (date, hour, arrived), count in (
            rejected.groupby(
                ["grab_date_local", "grab_hour_local", "arrive_date_local"]
            )
            .size()
            .items()
        ):
            cutoff_rows.append(
                {
                    "reason": reason,
                    "grab_date_local": date,
                    "grab_hour_local": hour,
                    "arrive_date_local": arrived,
                    "count": int(count),
                }
            )
        exclude(reason, mask)

    data["y_minutes"] = duration_minutes(data.grab_time, data.arrive_time)
    promise_valid = local_time(data.estimate_arrived_time).notna()
    data["p_minutes"] = duration_minutes(
        data.grab_time, data.estimate_arrived_time
    ).where(promise_valid)
    data["p_nonnegative_minutes"] = data.p_minutes.clip(lower=0)
    coordinate_pairs = {
        name: coordinate_degrees(data[f"{name}_lat"], data[f"{name}_lng"])
        for name in ["sender", "recipient", "grab"]
    }
    data["courier_to_sender_km"] = haversine_km(
        *coordinate_pairs["grab"], *coordinate_pairs["sender"]
    )
    data["sender_to_recipient_km"] = haversine_km(
        *coordinate_pairs["sender"], *coordinate_pairs["recipient"]
    )
    hour_fraction = (
        data.grab_datetime_local.dt.hour
        + data.grab_datetime_local.dt.minute / 60
        + data.grab_datetime_local.dt.second / 3600
    )
    data["grab_hour_local"] = data.grab_datetime_local.dt.hour
    data["grab_time_sin"] = np.sin(2 * np.pi * hour_fraction / 24)
    data["grab_time_cos"] = np.cos(2 * np.pi * hour_fraction / 24)
    data["area_id"] = data.da_id.astype("string")
    valid_creation = local_time(data.platform_order_time).notna()
    data["order_age_minutes"] = duration_minutes(
        data.platform_order_time, data.grab_time
    ).where(valid_creation)

    check(
        "same_order_never_crosses_sets",
        data.groupby("order_id").split.nunique().le(1).all(),
    )
    check("one_row_per_order", data.order_id.is_unique)
    check(
        "only_nonprebook_accepted",
        data.is_prebook.eq(0).all() and data.is_courier_grabbed.eq(1).all(),
    )
    check("dt_preserved", data.dt.equals(raw.loc[data.index, "dt"]))
    check(
        "all_targets_positive_finite",
        (np.isfinite(data.y_minutes) & data.y_minutes.gt(0)).all(),
    )
    check(
        "no_unknown_history_in_final_data",
        data.had_prior_dispatch.isin([0, 1]).all(),
        "Unknown history would stop for explicit review, not be imputed.",
    )
    for distance in FEATURE_GROUPS["D"]:
        valid = data[distance].dropna()
        check(
            f"{distance}_finite_nonnegative", (np.isfinite(valid) & valid.ge(0)).all()
        )
    for split, boundary in [("train", "2022-10-21"), ("validation", "2022-10-23")]:
        check(
            f"{split}_labels_strictly_before_cutoff",
            data.loc[data.split.eq(split), "arrive_datetime_local"]
            .lt(pd.Timestamp(boundary, tz="Asia/Shanghai"))
            .all(),
        )
    actual_duration = (
        data.arrive_datetime_local - data.grab_datetime_local
    ).dt.total_seconds() / 60
    check(
        "all_durations_equal_timezone_aware_subtraction",
        np.allclose(data.y_minutes, actual_duration),
    )
    crossday = data.grab_datetime_local.dt.date.ne(data.arrive_datetime_local.dt.date)
    check(
        "real_crossday_durations_preserved",
        np.allclose(data.loc[crossday, "y_minutes"], actual_duration.loc[crossday]),
        f"Cross-calendar-day retained records={int(crossday.sum())}.",
    )
    queries = data[["order_id", "waybill_id", "grab_time"]]
    future = queries[["order_id"]].copy()
    future["waybill_id"] = (
        np.arange(len(future), dtype=np.int64) + raw.waybill_id.max() + 1
    )
    future["dispatch_time"] = (
        max(int(raw.dispatch_time.max()), int(data.grab_time.max())) + 86400
    )
    future_flags = prior_dispatch(
        pd.concat([history, future], ignore_index=True), queries
    )
    check(
        "future_dispatch_invariance_all_retained_orders",
        future_flags.equals(data.had_prior_dispatch),
        f"One artificial future event appended for each of {len(data)} retained orders; no ID or event exported.",
    )
    check(
        "flow_conserves_raw_rows",
        len(raw) == sum(row["excluded"] for row in flow) + len(data),
    )
    check("exclusive_exclusion_reasons", int(reasons.eq("retained").sum()) == len(data))
    with source.open("rb") as f:
        check(
            "raw_sha256_unchanged",
            hashlib.file_digest(f, "sha256").hexdigest() == original_hash,
        )

    summary_rows, missing_rows = [], []
    feature_cols = FEATURE_GROUPS["H"]
    for name in ["train", "validation", "test"]:
        group = data.loc[data.split.eq(name)]
        summary_rows.append(
            {
                "split": name,
                "records": len(group),
                "orders": group.order_id.nunique(),
                "grab_date_min": group.grab_date_local.min(),
                "grab_date_max": group.grab_date_local.max(),
                "missing_p": int(group.p_minutes.isna().sum()),
                "p_negative": int(group.p_minutes.lt(0).sum()),
                "had_prior_dispatch_0": int(group.had_prior_dispatch.eq(0).sum()),
                "had_prior_dispatch_1": int(group.had_prior_dispatch.eq(1).sum()),
                "had_prior_dispatch_missing": int(
                    group.had_prior_dispatch.isna().sum()
                ),
                "rows_with_missing_features": int(
                    group[feature_cols].isna().any(axis=1).sum()
                ),
            }
        )
        for col in feature_cols:
            missing_rows.append(
                {
                    "split": name,
                    "feature": col,
                    "missing": int(group[col].isna().sum()),
                    "records": len(group),
                }
            )
    summary = pd.DataFrame(summary_rows)
    output.mkdir(exist_ok=True)
    data.to_csv(output / "prepared_orders.csv.gz", index=False, compression="gzip")
    # Local exclusion audit contains row identities; never write these to results/.
    audit = raw[["order_id", "waybill_id", "dt"]].copy()
    audit["exclusion_reason"] = reasons
    audit["split"] = data.split.reindex(raw.index).fillna("excluded")
    audit.to_csv(output / "row_disposition.csv.gz", index=False, compression="gzip")
    pd.DataFrame(flow).to_csv(
        results / "cleaning_flow.csv", index=False, encoding="utf-8-sig"
    )
    summary.to_csv(results / "split_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(missing_rows).to_csv(
        results / "split_feature_missing.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(
        cutoff_rows,
        columns=[
            "reason",
            "grab_date_local",
            "grab_hour_local",
            "arrive_date_local",
            "count",
        ],
    ).to_csv(results / "label_cutoff_exclusions.csv", index=False, encoding="utf-8-sig")
    outside_counts.rename("count").to_csv(
        results / "outside_window_counts.csv", encoding="utf-8-sig"
    )
    pd.DataFrame(checks).to_csv(
        results / "preparation_checks.csv", index=False, encoding="utf-8-sig"
    )
    manifest = {
        "stage": 3,
        "source_sha256": original_hash,
        "prepared_sha256": hashlib.sha256(
            (output / "prepared_orders.csv.gz").read_bytes()
        ).hexdigest(),
        "coordinate_divisor": 1000000,
        "earth_radius_km": EARTH_RADIUS_KM,
        "timezone": "Asia/Shanghai",
        "feature_groups": FEATURE_GROUPS,
        "target": "y_minutes",
        "platform_reference": ["p_minutes", "p_nonnegative_minutes"],
        "never_use_as_predictors": [
            "arrive_time",
            "fetch_time",
            "y_minutes",
            "split",
            "p_minutes",
            "p_nonnegative_minutes",
        ],
        "local_row_level_outputs": [
            "data/processed/prepared_orders.csv.gz",
            "data/processed/row_disposition.csv.gz",
        ],
        "fitted_transforms": False,
        "model_training": False,
        "plots": False,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "limitations": [
            "Recorded promise snapshot availability unconfirmed.",
            "Recorded courier location event-time descriptions conflict across official sources.",
            "Coordinate /1e6 rule selected by author; shifted spherical distances are approximate.",
            "Label cutoffs can exclude slow boundary orders; terminal incomplete orders may be unobserved.",
        ],
    }
    (results / "preparation_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(f"Prepared {len(data):,} orders.")


if __name__ == "__main__":
    main()
