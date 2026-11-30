"""Compute descriptive statistics using training orders only.

OpenAI Codex assisted with implementation.
"""

from pathlib import Path
import hashlib
import json
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from common.exploration import (
    load_training_only,
    numeric_summary,
    duration_by_group,
    distance_bins,
    save_figure,
    plot_hourly_counts,
    plot_hourly_duration,
    plot_distance_relation,
)


def main():
    started = time.perf_counter()
    out = ROOT / "results/exploration"
    plots = ROOT / "results/exploration/plots"
    if out.exists() or plots.exists():
        raise FileExistsError(
            "EDA output already exists; retained without overwriting."
        )
    source = ROOT / "data/processed/prepared_orders.csv.gz"
    with source.open("rb") as f:
        before = hashlib.file_digest(f, "sha256").hexdigest()
    # No exploration takes place before this helper has selected split==train.
    train = load_training_only(source)
    n = len(train)
    banner = f"Train: 2022-10-17 to 2022-10-20 | Asia/Shanghai | N={n:,} completed nonprebook orders"
    # English labels and captions use matplotlib's bundled cross-platform font.
    selected_font = "DejaVu Sans"
    plt.rcParams.update(
        {
            "font.family": selected_font,
            "axes.unicode_minus": False,
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    out.mkdir(parents=True)
    plots.mkdir(parents=True)

    overview = pd.DataFrame(
        [
            {"metric": name, "value": value}
            for name, value in [
                ("orders", train.order_id.nunique()),
                ("couriers", train.courier_id.nunique()),
                ("merchants", train.poi_id.nunique()),
                ("areas", train.area_id.nunique()),
                ("grab_date_min", train.grab_date_local.min()),
                ("grab_date_max", train.grab_date_local.max()),
            ]
        ]
    )
    overview.to_csv(out / "overview.csv", index=False, encoding="utf-8-sig")
    units = {
        "y_minutes": "minutes",
        "courier_to_sender_km": "km",
        "sender_to_recipient_km": "km",
        "order_age_minutes": "minutes",
    }
    stats = numeric_summary(train, units)
    stats.to_csv(out / "numeric_summary.csv", index=False, encoding="utf-8-sig")
    hourly = duration_by_group(train, "grab_hour_local").reindex(range(24))
    hourly.index.name = "grab_hour_local"
    hourly["n"] = hourly.n.fillna(0).astype(int)
    hourly["missing_y"] = hourly.missing_y.fillna(0).astype(int)
    hourly.reset_index().to_csv(
        out / "hourly_duration.csv", index=False, encoding="utf-8-sig"
    )
    hourly[["n"]].reset_index().to_csv(
        out / "hourly_counts.csv", index=False, encoding="utf-8-sig"
    )
    assert hourly.n.sum() == n
    interpretations = []

    caption = plot_hourly_counts(hourly, banner, plots / "hourly_counts.png")
    interpretations.append(("hourly_counts.png", "每小时接单量", caption))

    y = train.y_minutes
    upper = float(y.quantile(0.99))
    hist_edges = np.linspace(0, upper, 61)
    hist_counts, _ = np.histogram(y.dropna(), bins=hist_edges)
    outside_n = int(y.gt(upper).sum())
    outside_fraction = outside_n / int(y.notna().sum())
    assert int(hist_counts.sum()) + outside_n == int(y.notna().sum())
    pd.DataFrame(
        {
            "lower_minutes": hist_edges[:-1],
            "upper_minutes": hist_edges[1:],
            "n": hist_counts,
        }
    ).to_csv(out / "duration_histogram.csv", index=False, encoding="utf-8-sig")
    mean, median, p90 = y.mean(), y.median(), y.quantile(0.90)
    caption = (
        f"Full training targets: mean {mean:.2f}, median {median:.2f}, P90 {p90:.2f} minutes. "
        f"The display stops at P99={upper:.2f} minutes; {outside_n:,} orders ({outside_fraction:.2%}) "
        "outside the plot remain in every statistic and subsequent experiment. A long duration alone is not a data error."
    )
    fig, ax = plt.subplots(figsize=(11, 7.6))
    ax.stairs(hist_counts, hist_edges, fill=True, color="#61a3a7", alpha=0.85)
    for value, label, color in [
        (mean, "Mean", "#bc453c"),
        (median, "Median", "#354a86"),
        (p90, "P90", "#a36c00"),
    ]:
        ax.axvline(
            value,
            color=color,
            linestyle="--",
            linewidth=1.8,
            label=f"{label}: {value:.2f} min",
        )
    ax.set(
        xlabel="Remaining duration after acceptance (minutes)",
        ylabel="Orders (count)",
        xlim=(0, upper),
        title=f"Training duration histogram | display 0–P99; outside={outside_fraction:.2%}",
    )
    ax.legend()
    fig.suptitle(banner + " | Reference lines use ALL training targets", fontsize=9)
    save_figure(fig, plots / "duration_histogram.png", caption)
    interpretations.append(("duration_histogram.png", "接单后剩余时长分布", caption))

    caption = plot_hourly_duration(hourly, banner, plots / "hourly_duration.png")
    interpretations.append(("hourly_duration.png", "每小时剩余时长", caption))

    bin_specs = {
        "learned_from": "split==train only",
        "method": "10 equal-frequency bins; linear quantiles; duplicate edges removed",
        "closure": "right-closed; first bin includes minimum",
        "units": "km",
        "variables": {},
    }
    relations = []
    names = {
        "courier_to_sender_km": (
            "记录的骑手位置至商家距离",
            "Recorded courier position to merchant distance",
        ),
        "sender_to_recipient_km": ("商家至客户距离", "Merchant to customer distance"),
    }
    for variable, (chinese, english) in names.items():
        edges, relation = distance_bins(train, variable)
        relations.append(relation)
        bin_specs["variables"][variable] = {
            "edges": edges.tolist(),
            "n_bins": len(edges) - 1,
            "missing_distance": int(train[variable].isna().sum()),
        }
        name = variable + "_duration.png"
        caption = plot_distance_relation(
            relation, chinese, english, banner, plots / name
        )
        interpretations.append((name, chinese + "与剩余时长", caption))
    pd.concat(relations, ignore_index=True).to_csv(
        out / "distance_duration.csv", index=False, encoding="utf-8-sig"
    )
    (out / "distance_bin_edges.json").write_text(
        json.dumps(bin_specs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    prior_rows = []
    for value, group in train.groupby("had_prior_dispatch"):
        prior_rows.append(
            {
                "had_prior_dispatch": int(value),
                "n": len(group),
                "order_age_missing": int(group.order_age_minutes.isna().sum()),
                "order_age_median_minutes": group.order_age_minutes.median(),
                "order_age_p90_minutes": group.order_age_minutes.quantile(0.90),
                "remaining_missing": int(group.y_minutes.isna().sum()),
                "remaining_median_minutes": group.y_minutes.median(),
                "remaining_p90_minutes": group.y_minutes.quantile(0.90),
            }
        )
    prior = pd.DataFrame(prior_rows)
    assert prior.n.sum() == n and set(prior.had_prior_dispatch) == {0, 1}
    prior.to_csv(
        out / "prior_dispatch_description.csv", index=False, encoding="utf-8-sig"
    )
    with source.open("rb") as f:
        after = hashlib.file_digest(f, "sha256").hexdigest()
    assert before == after
    manifest = {
        "stage": 4,
        "training_rows": n,
        "training_dates": ["2022-10-17", "2022-10-20"],
        "selection": "First pass reads split only; second pass skiprows excludes all nontrain rows before loading targets.",
        "loaded_columns": train.columns.tolist(),
        "validation_test_targets_loaded": False,
        "input_sha256_before": before,
        "input_sha256_after": after,
        "bin_definitions": "distance_bin_edges.json",
        "histogram_display_min_minutes": 0,
        "histogram_display_max_minutes": upper,
        "histogram_outside_count": outside_n,
        "histogram_outside_fraction": outside_fraction,
        "full_training_stats_keep_long_tail": True,
        "font": selected_font,
        "model_fitting": False,
        "parameter_selection": False,
        "new_model_features": False,
        "matplotlib_version": matplotlib.__version__,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(stats.to_string(index=False))
    print(f"Training descriptions saved: {n:,} orders.")


if __name__ == "__main__":
    main()
