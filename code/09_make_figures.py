"""Generate the four main paper figures and copy context-ablation PDFs.

OpenAI Codex assisted with implementation.
"""

from pathlib import Path
import argparse
import shutil
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUT,
        help="Destination for the four English figure PDFs.",
    )
    parser.add_argument(
        "--ablation-dir",
        type=Path,
        help="Stage 08 output directory; default: results/context_ablation.",
    )
    args = parser.parse_args()
    destination = args.output_dir.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    paths = [
        "results/exploration/duration_histogram.csv",
        "results/exploration/hourly_counts.csv",
        "results/exploration/distance_duration.csv",
        "results/test/group_metrics.csv",
    ]
    hist, hours, distances, groups = [
        pd.read_csv(ROOT / p, float_precision="round_trip") for p in paths
    ]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    for ax, var, title in zip(
        axes,
        ["courier_to_sender_km", "sender_to_recipient_km"],
        [
            "(a) Recorded courier to merchant",
            "(b) Merchant to customer",
        ],
    ):
        frame = distances.loc[distances.variable.eq(var)].sort_values("bin")
        x = frame.distance_median_km.to_numpy()
        ax.fill_between(
            x,
            frame.p25_minutes.to_numpy(),
            frame.p75_minutes.to_numpy(),
            color="#4c78a8",
            alpha=0.22,
        )
        ax.plot(x, frame.median_minutes, "o-", color="#3275a8", ms=3)
        ax.set(
            title=title,
            xlabel="Distance (km)",
            ylabel="Remaining duration (minutes)",
        )
        ax.spines[["top", "right"]].set_visible(False)
        counts = [f"{v:,}" for v in frame.n]
        ax.text(
            0.5,
            -0.32,
            "N by bin (left to right):"
            + "\n"
            + ", ".join(counts[:5])
            + "\n"
            + ", ".join(counts[5:]),
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=6.5,
        )
    fig.subplots_adjust(left=0.08, right=0.98, top=0.9, bottom=0.36, wspace=0.35)
    fig.savefig(destination / "figure_1_en.pdf")
    plt.close(fig)
    styles = [
        (
            "platform_raw",
            "#D55E00",
            "s",
            "Recorded platform promise",
        ),
        (
            "platform_calibrated",
            "#0072B2",
            "^",
            "Training-fitted offset",
        ),
        ("M4", "#009E73", "o", "M4"),
    ]
    panels = [
        (
            "sender_to_recipient_km",
            ["[0,1)", "[1,2)", "[2,3)", "[3,5)", "[5,+inf)"],
            ["[0,1)", "[1,2)", "[2,3)", "[3,5)", "[5,+∞)"],
            "(a) Merchant-to-customer distance (km)",
        ),
        (
            "grab_time_Asia_Shanghai",
            ["[11:00,13:00)", "[17:00,20:00)", "other"],
            ["11:00–13:00", "17:00–20:00", "Other"],
            "(b) Acceptance time (Beijing time)",
        ),
        (
            "had_prior_dispatch",
            ["0", "1"],
            [
                "Not observed (0)",
                "Observed (1)",
            ],
            "(c) Prior dispatch",
        ),
        (
            "platform",
            ["valid p<0", "valid p>=0"],
            ["p<0", "p≥0"],
            "(d) Sign of raw platform time",
        ),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.8, 5.1))
    for ax, (dimension, bins, labels, title) in zip(axes.flat, panels):
        count = None
        for method, color, marker, label in styles:
            frame = (
                groups.loc[groups.dimension.eq(dimension) & groups.method.eq(method)]
                .assign(group=lambda f: f.group.astype(str))
                .set_index("group")
                .loc[bins]
            )
            if count is None:
                count = frame.n.astype(int).tolist()
            assert count == frame.n.astype(int).tolist()
            ax.plot(
                range(len(bins)),
                frame.mae_minutes,
                marker=marker,
                color=color,
                label=label,
                lw=1.2,
                ms=4,
            )
        ax.set_xticks(
            range(len(bins)),
            [label + "\nN=" + f"{n:,}" for label, n in zip(labels, count)],
            fontsize=7,
        )
        ax.set(title=title, ylabel="MAE (minutes)", ylim=(0, None))
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=0.1, y=0.15)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8)
    fig.subplots_adjust(
        left=0.08, right=0.98, top=0.88, bottom=0.12, wspace=0.33, hspace=0.65
    )
    fig.savefig(destination / "figure_2_en.pdf")
    plt.close(fig)
    for number in ["a1", "a2"]:
        fig, ax = plt.subplots(figsize=(6.4, 2.5), layout="constrained")
        if number == "a1":
            ax.bar(
                (hist.lower_minutes + hist.upper_minutes) / 2,
                hist.n,
                width=hist.upper_minutes - hist.lower_minutes,
                color="#4c78a8",
                edgecolor="white",
                lw=0.3,
            )
            ax.set(
                xlabel="Remaining duration (minutes)",
                ylabel="Training orders",
                xlim=(hist.lower_minutes.min(), hist.upper_minutes.max()),
            )
        else:
            ax.bar(hours.grab_hour_local, hours.n, color="#4c78a8")
            ax.set(
                xlabel="Acceptance hour (Beijing time)",
                ylabel="Orders across four training days",
                xticks=np.arange(0, 24, 2),
                xlim=(-0.7, 23.7),
            )
        ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(destination / f"figure_{number}_en.pdf")
        plt.close(fig)

    ablation = args.ablation_dir or ROOT / "results/context_ablation"
    supplementary = destination / "context_ablation"
    supplementary.mkdir(parents=True, exist_ok=True)
    for name in ["context_contributions", "all_models_mae"]:
        shutil.copy2(
            ablation / "figures" / f"{name}.pdf",
            supplementary / f"{name}.pdf",
        )


if __name__ == "__main__":
    main()
