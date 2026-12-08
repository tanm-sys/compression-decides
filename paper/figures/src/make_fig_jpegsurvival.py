"""Rebuild Figure 6: detector evasion after one JPEG recompression round."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MUTED, OI, ROOT, TEXT, apply_style, detector_name, polish, save_png

DETECTORS = [
    "indistadv",
    "indist",
    "npr",
    "smogy_swin",
    "nyuad_3cls",
    "ateeqq_siglip",
    "hfvit",
    "hemgg",
]

STYLE = {
    "indistadv": dict(color=OI["blue"], linestyle="-", marker="o"),
    "indist": dict(color=OI["orange"], linestyle=(0, (5, 2)), marker="s"),
    "npr": dict(color=OI["green"], linestyle=(0, (4, 2, 1, 2)), marker="^"),
    "smogy_swin": dict(color=OI["vermillion"], linestyle=(0, (1, 1.4)), marker="D"),
    "nyuad_3cls": dict(color=OI["purple"], linestyle=(0, (3, 1.5, 1, 1.5, 1, 1.5)), marker="P"),
    "ateeqq_siglip": dict(color=OI["sky"], linestyle=(0, (6, 2, 1, 2)), marker="v"),
    "hfvit": dict(color="#B88A00", linestyle=(0, (2, 1.2)), marker="X"),
    "hemgg": dict(color="#747D88", linestyle=(0, (4, 1.5, 1, 1.5)), marker="h"),
}


def main():
    apply_style()
    raw = json.loads((ROOT / "results" / "jpeg_sweep.json").read_text())
    qualities = sorted((int(q) for q in raw.keys()), reverse=False)
    qkeys = [str(q) for q in qualities]

    fig, ax = plt.subplots(figsize=(8.0, 5.0), layout="constrained")

    ax.axvspan(80, 95, color=OI["yellow"], alpha=0.17, zorder=0)
    ax.text(
        87.5,
        0.35,
        "platform recompression range\nJPEG q80–q95",
        ha="center",
        va="center",
        fontsize=8.5,
        color="#6B5600",
        linespacing=1.35,
        zorder=2,
    )

    for key in DETECTORS:
        vals = [float(raw[q][key]["ev_adv"]) for q in qkeys]
        st = STYLE[key]
        ax.plot(
            qualities,
            vals,
            linewidth=1.65,
            markersize=4.6,
            markeredgewidth=0.7,
            markeredgecolor="white",
            label=detector_name(key),
            zorder=3,
            **st,
        )

    worst = [float(raw[q]["pool_min"]) for q in qkeys]
    ax.plot(
        qualities,
        worst,
        color="black",
        linestyle="-",
        linewidth=3.2,
        marker="o",
        markersize=4.7,
        markerfacecolor="black",
        markeredgecolor="white",
        markeredgewidth=0.7,
        label="joint worst case",
        zorder=5,
    )

    zero_counts = {
        q: sum(float(raw[str(q)][key]["ev_adv"]) == 0.0 for key in DETECTORS)
        for q in qualities if q < 90
    }
    if zero_counts and len(set(zero_counts.values())) == 1:
        count = next(iter(zero_counts.values()))
        ax.annotate(
            f"{count} of {len(DETECTORS)} detectors sit at zero\nfor every quality below q90",
            xy=(70, 0.012),
            xytext=(55.5, 0.27),
            arrowprops=dict(arrowstyle="->", color=MUTED, linewidth=0.9, shrinkA=2, shrinkB=3),
            fontsize=8.6,
            color=TEXT,
            ha="left",
            va="center",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#C8CDD3", linewidth=0.8),
            zorder=6,
        )

    ax.set_xlim(48, 102)
    ax.set_ylim(-0.025, 1.06)
    ax.set_xticks([50, 60, 70, 80, 90, 100])
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_xlabel("JPEG quality (higher values mean less compression)\n← increasing compression")
    ax.set_ylabel("Evasion rate under attack")
    ax.set_title("One Recompression Round Restores or Breaks Detectors", loc="left", pad=10)
    polish(ax, grid_axis="y")
    ax.grid(axis="x", color="#EEF0F2", linewidth=0.55, alpha=0.7)

    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.015, 0.5),
        borderaxespad=0.0,
        handletextpad=0.65,
        labelspacing=0.55,
    )

    out = save_png(fig, "fig_jpegsurvival.png", dpi=200)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
