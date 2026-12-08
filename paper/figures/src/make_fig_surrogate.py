"""Rebuild Figure 7: transfer evasion by surrogate training proximity."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGDIR, MUTED, OI, TEXT, apply_style, polish, save_png

N = 40
CATEGORIES = [
    ("same-data", 0.900),
    ("disjoint-prompts", 0.700),
    ("different-generator", 0.450),
    ("backbone-only-NPR", 0.000),
]
HETEROGENEOUS_FLOOR = 0.05


def wilson_interval(k, n, z=1.959963984540054):
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def main():
    apply_style()
    fig = plt.figure(figsize=(7.0, 5.0), layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.075], hspace=0.02)
    ax = fig.add_subplot(gs[0, 0])
    foot = fig.add_subplot(gs[1, 0])
    foot.axis("off")

    x = np.arange(len(CATEGORIES))
    vals = np.array([v for _, v in CATEGORIES])
    counts = np.rint(vals * N).astype(int)
    intervals = np.array([wilson_interval(int(k), N) for k in counts])
    lower = vals - intervals[:, 0]
    upper = intervals[:, 1] - vals

    colors = [OI["blue"], OI["blue"], OI["blue"], "#8A919B"]
    bars = ax.bar(
        x,
        vals,
        width=0.62,
        color=colors,
        edgecolor="white",
        linewidth=0.8,
        zorder=3,
    )
    ax.errorbar(
        x,
        vals,
        yerr=np.vstack([lower, upper]),
        fmt="none",
        ecolor="#30363E",
        elinewidth=1.25,
        capsize=4,
        capthick=1.1,
        zorder=4,
    )

    ref = ax.axhline(
        HETEROGENEOUS_FLOOR,
        color=OI["vermillion"],
        linestyle=(0, (5, 3)),
        linewidth=1.5,
        zorder=2,
        label="heterogeneous-family floor (0.05)",
    )

    for rect, val, hi in zip(bars, vals, intervals[:, 1]):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            hi + 0.026,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color=TEXT,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([name for name, _ in CATEGORIES], rotation=22, ha="right")
    ax.set_ylim(0, 1.06)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("Transfer evasion rate")
    ax.set_xlabel("Surrogate relationship to the target detector")
    ax.set_title("Training-Data Proximity Controls Transfer", loc="left", pad=10)
    polish(ax, grid_axis="y")

    ax.legend(handles=[ref], loc="upper right", bbox_to_anchor=(0.99, 0.94), handlelength=2.8)
    foot.text(
        0.0,
        0.45,
        "Error bars: Wilson 95% confidence intervals, n = 40 per condition.",
        transform=foot.transAxes,
        ha="left",
        va="center",
        fontsize=8.5,
        color=MUTED,
    )

    out = save_png(fig, "fig_surrogate.png", dpi=200)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
