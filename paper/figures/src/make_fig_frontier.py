"""Rebuild Figure 4: perceptual-cost versus evasion frontier."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MUTED, OI, TEXT, apply_style, polish, save_png


def main():
    apply_style()
    fig = plt.figure(figsize=(7.4, 5.55), layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.105], hspace=0.02)
    ax = fig.add_subplot(gs[0, 0])
    foot = fig.add_subplot(gs[1, 0])
    foot.axis("off")

    # Directly reported operating points; uncompressed and post-compression
    # evasion are distinguished in the point labels and footnote.
    points = {
        "champion": dict(x=0.031, y=1.00),
        "universal": dict(x=0.126, y=1.00),
        "jpeg16": dict(x=0.27, y=0.13),
        "jpeg20": dict(x=0.32, y=0.25),
        "lowfreq": dict(x=0.15, y=0.38),
        "physnoise": dict(x=0.006, y=0.00),
    }

    ax.scatter(
        points["universal"]["x"], points["universal"]["y"],
        s=76, marker="o", color=OI["orange"], edgecolor="#5F4100", linewidth=0.9, zorder=4,
    )
    ax.scatter(
        points["lowfreq"]["x"], points["lowfreq"]["y"],
        s=82, marker="P", color=OI["green"], edgecolor="#064A38", linewidth=0.9, zorder=4,
    )
    ax.scatter(
        points["jpeg16"]["x"], points["jpeg16"]["y"],
        s=92, marker="D", facecolor="white", edgecolor=OI["vermillion"], linewidth=1.7, zorder=4,
    )
    ax.scatter(
        points["jpeg20"]["x"], points["jpeg20"]["y"],
        s=102, marker="d", facecolor="white", edgecolor=OI["purple"], linewidth=1.7, zorder=4,
    )
    ax.scatter(
        points["physnoise"]["x"], points["physnoise"]["y"],
        s=86, marker="^", facecolor="white", edgecolor=OI["purple"], linewidth=1.6, zorder=4,
    )
    ax.scatter(
        points["champion"]["x"], points["champion"]["y"],
        s=300, marker="*", color=OI["blue"], edgecolor="#123F5D", linewidth=0.9, zorder=6,
    )

    ax.annotate(
        "champion\ncontinuous: 1.00\nshipped PNG: 0.78",
        xy=(0.031, 1.00),
        xytext=(0.043, 0.76),
        arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.9, shrinkA=2, shrinkB=5),
        fontsize=8.5,
        ha="left",
        va="center",
        linespacing=1.35,
        zorder=7,
    )
    ax.annotate(
        "universal fixed budget\ncontinuous: 1.00",
        xy=(0.126, 1.00),
        xytext=(0.126, 1.035),
        fontsize=8.5,
        ha="center",
        va="bottom",
        linespacing=1.3,
        zorder=7,
    )
    ax.annotate(
        "low-frequency delta\nJPEG-q85 survival: 0.38",
        xy=(0.15, 0.38),
        xytext=(0.061, 0.39),
        arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8, shrinkA=2, shrinkB=4),
        fontsize=8.5,
        ha="right",
        va="center",
        linespacing=1.3,
        zorder=7,
    )
    ax.annotate(
        "JPEG-aware ε=16/255\nq85 survival: 0.13",
        xy=(0.27, 0.13),
        xytext=(0.19, 0.045),
        arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8, shrinkA=2, shrinkB=4),
        fontsize=8.5,
        ha="center",
        va="center",
        linespacing=1.3,
        zorder=7,
    )
    ax.annotate(
        "JPEG-aware ε=20/255\nq85 survival: 0.25",
        xy=(0.32, 0.25),
        xytext=(0.335, 0.33),
        arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8, shrinkA=2, shrinkB=4),
        fontsize=8.5,
        ha="center",
        va="center",
        linespacing=1.3,
        zorder=7,
    )
    ax.annotate(
        "camera-noise basis\npool worst case: 0.00\nNPR-only steering: 0.55",
        xy=(0.006, 0.00),
        xytext=(0.0064, 0.15),
        arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8, shrinkA=2, shrinkB=4),
        fontsize=8.5,
        ha="left",
        va="center",
        linespacing=1.3,
        zorder=7,
    )

    ax.set_xscale("log")
    ax.set_xlim(0.0045, 0.43)
    ax.set_ylim(-0.045, 1.09)
    ax.xaxis.set_major_locator(FixedLocator([0.005, 0.01, 0.03, 0.1, 0.3]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("LPIPS perceptual cost (log scale; VGG unless noted)")
    ax.set_ylabel("Evasion rate")
    ax.set_title("Perceptual Cost Versus Attack Success", loc="left", pad=10)
    polish(ax, grid_axis="both")

    foot.text(
        0.0,
        0.78,
        "Closed continuous-space points show uncompressed pool evasion; JPEG-aware and low-frequency points show JPEG-q85 survival.\n"
        "Camera-noise cost is LPIPS-Alex (mixed perceptual backbone); all other costs are LPIPS-VGG.",
        transform=foot.transAxes,
        ha="left",
        va="top",
        fontsize=8.2,
        color=MUTED,
        linespacing=1.35,
    )

    out = save_png(fig, "fig_frontier.png", dpi=200)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
