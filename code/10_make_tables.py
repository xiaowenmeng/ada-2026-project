"""Generate all twelve paper tables from saved analysis results.

OpenAI Codex assisted with implementation.
"""

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from common.io import read_json
from common.data_preparation import FEATURE_GROUPS


def generate(destination, ablation_dir=None):
    destination.mkdir(parents=True, exist_ok=True)

    def csv(path):
        return pd.read_csv(ROOT / path, float_precision="round_trip")

    def record(path):
        return read_json(ROOT / path)

    def write(name, headers, rows):
        pd.DataFrame(rows, columns=headers).to_csv(
            destination / f"{name.lower()}.csv", index=False, encoding="utf-8-sig"
        )

    # Schema, not manually duplicated feature definitions, drives Table 1.
    descriptions = {
        "courier_to_sender_km": "recorded courier-to-merchant distance",
        "sender_to_recipient_km": "merchant-to-customer distance",
        "grab_time_sin": "sine of acceptance time",
        "grab_time_cos": "cosine of acceptance time",
        "area_id": "area",
        "order_age_minutes": "order age",
        "had_prior_dispatch": "prior-dispatch indicator",
    }
    rows = []
    previous = []
    for group, models in [
        ("D", "M1: Ridge-D; M2: LightGBM-D"),
        ("C", "M3: Ridge-C; M4: LightGBM-C"),
        ("H", "S1: supplementary history model"),
    ]:
        additions = [
            descriptions[c] for c in FEATURE_GROUPS[group] if c not in previous
        ]
        rows.append(
            [
                group,
                (previous and f'{"D" if group == "C" else "C"} + ' or "")
                + ", ".join(additions),
                models,
            ]
        )
        previous = FEATURE_GROUPS[group]
    write("table_1", ["Feature group", "Inputs", "Main models"], rows)

    flow = csv("results/cleaning_flow.csv")
    names = {
        "exact_duplicate_business_row": "Exact duplicate business rows",
        "unknown_prebook_flag": "Unknown reservation status",
        "prebook": "Reservations",
        "unknown_acceptance_flag": "Unknown acceptance status",
        "not_accepted": "Not accepted",
        "invalid_grab_or_arrive": "Invalid acceptance or arrival",
        "arrive_not_after_grab": "Arrival not after acceptance",
        "grab_outside_2022_10_17_to_24": "Acceptance outside the window",
        "train_label_not_available_before_2022_10_21": "Training label unavailable before next stage",
        "validation_label_not_available_before_2022_10_23": "Validation label unavailable before next stage",
    }
    rows = [["Raw dispatch attempts", "---", f"{int(flow.iloc[0].before):,}"]]
    for r in flow.itertuples():
        if r.excluded:
            rows.append([names[r.reason], f"{r.excluded:,}", f"{r.remaining:,}"])
    write("table_2", ["Stage", "Excluded", "Retained"], rows)

    splits = csv("results/split_summary.csv")
    rows = [
        [r.split.title(), f"{r.grab_date_min} to {r.grab_date_max}", f"{r.orders:,}"]
        for r in splits.itertuples()
    ]
    rows.append(["Total", "All dates above", f"{splits.orders.sum():,}"])
    write("table_3", ["Split", "Acceptance dates (Beijing time)", "Orders"], rows)

    configs = record("results/model_selection/selected_configs.json")
    rows = []
    for name in ["M1", "M2", "M3", "M4"]:
        c = configs[name]
        settings = (
            "alpha=" + str(c["alpha"])
            if c["family"] == "Ridge"
            else f"{c['num_leaves']} leaves, minimum leaf size {c['min_child_samples']}, L2 penalty {c['reg_lambda']}"
        )
        rows.append(
            [
                f"{name}: {c['family']}-{c['group']}",
                settings,
                c["best_iteration"] or "---",
                f"{c['mae_minutes']:.3f}",
            ]
        )
    write(
        "table_4",
        ["Model", "Selected settings", "Rounds", "Validation MAE (min)"],
        rows,
    )

    overall = csv("results/test/overall_metrics_common.csv").set_index("method")
    labels = {
        "B1_distance_OLS": "Distance OLS",
        "platform_raw": "Raw platform time",
        "platform_nonnegative": "Nonnegative platform time",
        "platform_calibrated": "Constant-offset baseline",
        "M1": "M1: Ridge-D",
        "M2": "M2: LightGBM-D",
        "M3": "M3: Ridge-C",
        "M4": "M4: LightGBM-C",
    }
    fields = ["mae_minutes", "rmse_minutes", "acc_at_10_pct", "bias_minutes"]
    rows = [
        [label, *[f"{overall.loc[method, f]:.3f}" for f in fields]]
        for method, label in labels.items()
    ]
    write(
        "table_5",
        ["Method", "MAE (min)", "RMSE (min)", "ACC@10 (\\%)", "Bias (min)"],
        rows,
    )

    differences = csv("results/test/overall_differences.csv").set_index("comparison")
    comparisons = [
        ("same_C_model", "M4 vs M3: same context, different model"),
        ("Ridge_context_selected_settings", "M3 vs M1: context for Ridge"),
        ("LightGBM_context_selected_settings", "M4 vs M2: context, separate selection"),
        ("context_fixed_M4_settings", r"M4 vs D_fixed: context, fixed settings"),
        ("history_supplement", "S1 vs M4: prior-dispatch indicator"),
    ]
    rows = []
    for key, name in comparisons:
        r = differences.loc[key]
        digits = 3 if key == "history_supplement" else 2
        relative_digits = 4 if key == "history_supplement" else 2
        rows.append(
            [
                name,
                f"{r.mae_improvement_seconds:.{digits}f}",
                f"{r.relative_mae_improvement_pct:.{relative_digits}f}",
                f"{r.acc_improvement_percentage_points:.3f}",
            ]
        )
    write(
        "table_6",
        [
            "Comparison",
            "MAE reduction (s)",
            "Relative MAE reduction (\\%)",
            "ACC@10 change (pp)",
        ],
        rows,
    )

    daily = csv("results/test/daily_metrics.csv")
    daily = daily.loc[daily.scope.eq("common_platform")].set_index(["date", "method"])
    dates = sorted(daily.index.get_level_values("date").unique())
    rows = [["Orders", *[f'{int(daily.loc[(d, "M4"), "n"]):,}' for d in dates]]]
    for f, name in zip(
        fields, ["M4 MAE (min)", "M4 RMSE (min)", r"M4 ACC@10 (%)", "M4 Bias (min)"]
    ):
        rows.append([name, *[f'{daily.loc[(d, "M4"), f]:.3f}' for d in dates]])
    rows.append(
        [
            "Offset MAE (min)",
            *[
                f'{daily.loc[(d, "platform_calibrated"), "mae_minutes"]:.3f}'
                for d in dates
            ],
        ]
    )
    rows.append(
        [
            "M4 MAE reduction versus offset (s)",
            *[
                f'{60*(daily.loc[(d, "platform_calibrated"), "mae_minutes"]-daily.loc[(d, "M4"), "mae_minutes"]):.2f}'
                for d in dates
            ],
        ]
    )
    write("table_7", ["Metric", *dates], rows)

    rows = []
    for path, name in [
        ("model_selection", "Formal model selection"),
        ("supplementary", "Supplementary experiments"),
        ("test", "Test evaluation"),
    ]:
        r = record(f"results/{path}/run_manifest.json")
        memory = r.get("peak_working_set_mib", r.get("process_peak_working_set_mib"))
        rows.append(
            [
                name,
                f'{r["elapsed_seconds"]:.3f}',
                "unavailable" if memory is None else f"{memory:.1f}",
            ]
        )
    write("table_B1", ["Stage", "Time (s)", "Peak working set (MiB)"], rows)

    groups = csv("results/test/group_metrics.csv")

    def group(dimension, value, method):
        found = groups.loc[
            groups.dimension.eq(dimension)
            & groups.group.astype(str).eq(value)
            & groups.method.eq(method)
        ]
        if len(found) != 1:
            raise ValueError(f"Expected one group row: {dimension}/{value}/{method}")
        return found.iloc[0]

    rows = []
    for value, label in [("0", "No observed history"), ("1", "Observed history")]:
        m = group("had_prior_dispatch", value, "M4")
        p = group("had_prior_dispatch", value, "platform_calibrated")
        rows.append(
            [
                label,
                f"{int(m.n):,}",
                f"{m.mae_minutes:.2f}",
                f"{p.mae_minutes:.2f}",
                f"{60*(p.mae_minutes-m.mae_minutes):.2f}",
            ]
        )
    write(
        "table_C1",
        ["Group", "N", "M4 MAE (min)", "Offset MAE (min)", "MAE reduction (s)"],
        rows,
    )
    rows = []
    for value, label in [("valid p<0", "p_i < 0"), ("valid p>=0", "p_i >= 0")]:
        m = group("platform", value, "M4")
        rows.append(
            [
                label,
                f"{int(m.n):,}",
                *[
                    f'{group("platform", value, method).mae_minutes:.2f}'
                    for method in [
                        "platform_raw",
                        "platform_nonnegative",
                        "platform_calibrated",
                        "M4",
                    ]
                ],
            ]
        )
    write(
        "table_C2",
        [
            "Group",
            "N",
            "Raw MAE (min)",
            "Nonnegative MAE (min)",
            "Offset MAE (min)",
            "M4 MAE (min)",
        ],
        rows,
    )
    daily_labels = {
        **labels,
        "D_fixed_M4": "D_fixed: LightGBM-D, fixed settings",
    }
    rows = [
        [label, *[f'{daily.loc[(date, method), "mae_minutes"]:.3f}' for date in dates]]
        for method, label in daily_labels.items()
    ]
    write("table_C3", ["Method", *dates], rows)

    ablation_dir = ablation_dir or ROOT / "results/context_ablation"
    pd.read_csv(ablation_dir / "results/table_d1.csv", dtype=str).to_csv(
        destination / "table_d1.csv", index=False, encoding="utf-8-sig"
    )
    print(f"Generated twelve tables in {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures/tables")
    parser.add_argument(
        "--ablation-dir",
        type=Path,
        help="Stage 08 output directory; default: results/context_ablation.",
    )
    args = parser.parse_args()
    generate(args.output_dir.resolve(), args.ablation_dir)
