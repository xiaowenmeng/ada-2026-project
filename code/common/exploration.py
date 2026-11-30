"""Training-only descriptive helpers; no model fitting or feature changes.

OpenAI Codex generated these helpers for the author's stage-4 EDA request.
"""

from pathlib import Path
import textwrap

import numpy as np
import pandas as pd


def load_training_only(path):
    """Pass 1 loads split only; pass 2 skips every nontraining row before parsing.

    Validation/test target columns are never loaded into a DataFrame. The gzip
    byte stream must be traversed, but only selected training rows are parsed.
    """
    membership = pd.read_csv(path, usecols=["split"])["split"].eq("train").to_numpy()
    columns = [
        "split",
        "order_id",
        "courier_id",
        "poi_id",
        "area_id",
        "grab_date_local",
        "grab_hour_local",
        "y_minutes",
        "courier_to_sender_km",
        "sender_to_recipient_km",
        "order_age_minutes",
        "had_prior_dispatch",
    ]
    train = pd.read_csv(
        path,
        usecols=columns,
        skiprows=lambda row: row > 0 and not membership[row - 1],
        dtype={"area_id": "string"},
    )
    if not train.split.eq("train").all() or len(train) != int(membership.sum()):
        raise ValueError("Training-only membership verification failed.")
    if len(train) != 262061 or not train.order_id.is_unique:
        raise ValueError(
            "Training sample differs from accepted stage-3 output; do not silently revise scope."
        )
    if (
        train.grab_date_local.min() != "2022-10-17"
        or train.grab_date_local.max() != "2022-10-20"
    ):
        raise ValueError("Unexpected training date range.")
    return train


def numeric_summary(data, columns):
    rows = []
    for column, unit in columns.items():
        s = data[column]
        rows.append(
            {
                "variable": column,
                "unit": unit,
                "n": int(s.notna().sum()),
                "missing": int(s.isna().sum()),
                "mean": s.mean(),
                "median": s.median(),
                "p90": s.quantile(0.90),
                "p99": s.quantile(0.99),
            }
        )
    return pd.DataFrame(rows)


def duration_by_group(data, group):
    g = data.groupby(group, observed=True)["y_minutes"]
    return pd.DataFrame(
        {
            "n": g.size(),
            "missing_y": g.apply(lambda s: int(s.isna().sum())),
            "p25_minutes": g.quantile(0.25),
            "median_minutes": g.median(),
            "p75_minutes": g.quantile(0.75),
        }
    )


def distance_bins(data, variable, n_bins=10):
    distance = data[variable]
    valid = distance.dropna()
    edges = np.unique(valid.quantile(np.linspace(0, 1, n_bins + 1)).to_numpy())
    if len(edges) < 2:
        raise ValueError(
            "Constant distance needs an explicit plot decision; no automatic scope change."
        )
    codes = pd.cut(distance, bins=edges, labels=False, include_lowest=True, right=True)
    grouped = duration_by_group(data.assign(eda_bin=codes), "eda_bin").reindex(
        range(len(edges) - 1)
    )
    grouped.index.name = "bin"
    grouped["n"] = grouped["n"].fillna(0).astype(int)
    grouped["missing_y"] = grouped["missing_y"].fillna(0).astype(int)
    grouped["distance_median_km"] = (
        distance.groupby(codes).median().reindex(grouped.index)
    )
    grouped["lower_km"] = edges[:-1]
    grouped["upper_km"] = edges[1:]
    grouped["variable"] = variable
    assert grouped.n.sum() == distance.notna().sum()
    return edges, grouped.reset_index()


def save_figure(fig, path, caption):
    """Keep the interpretation visibly below the plot itself."""
    import matplotlib.pyplot as plt

    wrapped = "\n".join(textwrap.wrap(caption, width=64, break_long_words=True))
    fig.tight_layout(rect=[0, 0.18, 1, 0.94])
    fig.text(0.04, 0.025, wrapped, fontsize=10, va="bottom", linespacing=1.5)
    fig.savefig(Path(path), dpi=180, facecolor="white")
    plt.close(fig)


def plot_hourly_counts(hourly, banner, path):
    import matplotlib.pyplot as plt

    peak = int(hourly.n.idxmax())
    caption = (
        f"Counts combine four training days. The peak hour is {peak:02d}:00–{peak:02d}:59 "
        f"with {hourly.n.max():,} orders. Sample coverage alone does not establish congestion or market demand."
    )
    fig, ax = plt.subplots(figsize=(11, 6.8))
    ax.bar(hourly.index, hourly.n, color="#3277a8")
    ax.set(
        xlabel="Acceptance hour (Asia/Shanghai)",
        ylabel="Orders (4-day total)",
        xticks=range(24),
        title="Training orders by acceptance hour | four days combined",
    )
    fig.suptitle(banner, fontsize=10)
    save_figure(fig, path, caption)
    return caption


def plot_hourly_duration(hourly, banner, path):
    import matplotlib.pyplot as plt

    valid = hourly.loc[hourly.n.gt(0)]
    low, high = int(valid.median_minutes.idxmin()), int(valid.median_minutes.idxmax())
    caption = (
        f"Hourly medians range from {valid.median_minutes.min():.2f} to "
        f"{valid.median_minutes.max():.2f} minutes, lowest at {low:02d}:00 and highest at {high:02d}:00. "
        "P25–P75 is the sample interquartile range, not a confidence interval. N combines four days; "
        "these descriptions do not establish congestion mechanisms or model quality."
    )
    fig, (ax, counts_ax) = plt.subplots(
        2, 1, figsize=(11, 8.2), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    ax.plot(
        hourly.index, hourly.median_minutes, marker="o", color="#3277a8", label="Median"
    )
    ax.fill_between(
        hourly.index,
        hourly.p25_minutes.to_numpy(),
        hourly.p75_minutes.to_numpy(),
        alpha=0.22,
        label="P25–P75 (not a confidence interval)",
    )
    ax.set(
        ylabel="Remaining duration (minutes)",
        title="Training remaining duration by acceptance hour",
    )
    ax.legend()
    counts_ax.bar(hourly.index, hourly.n, color="#999999")
    counts_ax.set(
        xlabel="Acceptance hour (Asia/Shanghai)",
        ylabel="N (4-day total)",
        xticks=range(24),
    )
    fig.suptitle(banner, fontsize=10)
    save_figure(fig, path, caption)
    return caption


def plot_distance_relation(relation, chinese, english, banner, path):
    import matplotlib.pyplot as plt

    x = relation.distance_median_km.to_numpy()
    if not np.isfinite(x).all() or not np.all(np.diff(x) > 0):
        raise ValueError(
            "Distance-bin medians must be finite and increasing for a numeric x-axis."
        )
    first, last = relation.iloc[0], relation.iloc[-1]
    caption = (
        f"{english}: the first and last bins have median durations of "
        f"{first.median_minutes:.2f} and {last.median_minutes:.2f} minutes. "
        "The x-axis uses within-bin distance medians. P25–P75 is the sample interquartile range, "
        "not a confidence interval. N combines four days. Lines describe bins, not causal effects or route times."
    )
    fig, (ax, counts_ax) = plt.subplots(
        2, 1, figsize=(12.5, 9.1), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    ax.plot(x, relation.median_minutes, marker="o", color="#3277a8", label="Median")
    ax.fill_between(
        x,
        relation.p25_minutes.to_numpy(),
        relation.p75_minutes.to_numpy(),
        alpha=0.22,
        label="P25–P75 (not a confidence interval)",
    )
    ax.set(
        ylabel="Remaining duration (minutes)", title=english + " vs remaining duration"
    )
    ax.legend()
    width = 0.55 * float(np.diff(x).min())
    counts_ax.bar(x, relation.n, width=width, color="#999999")
    for pos, count in zip(x, relation.n):
        counts_ax.text(pos, count, f"{count:,}", ha="center", va="bottom", fontsize=8)
    counts_ax.set_ylim(0, relation.n.max() * 1.30)
    counts_ax.set(
        xlabel="Within-bin distance median (km; original training bins)",
        ylabel="N (orders, 4 days)",
        xticks=x,
    )
    counts_ax.set_xticklabels(
        [f"{value:.3f}" for value in x], rotation=35, ha="right", fontsize=9
    )
    fig.suptitle(banner + " | Anonymous approximate spherical distances", fontsize=9)
    save_figure(fig, path, caption)
    return caption
