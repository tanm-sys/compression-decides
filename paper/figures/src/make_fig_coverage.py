"""Rebuild Figure 3: per-detector clean versus attacked evasion dumbbell chart."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DETECTOR_ORDER, MUTED, OI, ROOT, TEXT, apply_style, detector_name, polish, save_png


def main():
    apply_style()
    data = json.loads((ROOT / "results" / "imperc_v1" / "coverage.json").read_text())["results"]

    rows = []
    for key in DETECTOR_ORDER:
        rec = data[key]
        rows.append({
            "key": key,
            "label": detector_name(key),
            "clean": float(rec["clean_ev"]),
            "adv": float(rec["adv_ev"]),
        })
    rows.sort(key=lambda r: (r["adv"] - r["clean"], r["adv"], r["label"]), reverse=True)

    fig = plt.figure(figsize=(7.3, 5.45), layout="constrained")
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.075], hspace=0.02)
    ax = fig.add_subplot(gs[0, 0])
    foot = fig.add_subplot(gs[1, 0])
    foot.axis("off")
    y = np.arange(len(rows))[::-1]

    for yi, row in zip(y, rows):
        ax.plot(
            [row["clean"], row["adv"]],
            [yi, yi],
            color="#B9C0C8",
            linewidth=2.6,
            zorder=1,
        )

    clean_scatter = ax.scatter(
        [r["clean"] for r in rows],
        y,
        s=58,
        facecolor="white",
        edgecolor="#59636F",
        linewidth=1.5,
        zorder=3,
        label="unattacked generated images",
    )
    adv_scatter = ax.scatter(
        [r["adv"] for r in rows],
        y,
        s=64,
        facecolor=OI["blue"],
        edgecolor="#123F5D",
        linewidth=0.9,
        zorder=4,
        label="under imperceptible attack",
    )

    for yi, row in zip(y, rows):
        delta = row["adv"] - row["clean"]
        if row["adv"] >= 0.94:
            tx = row["adv"] - 0.027
            ha = "right"
        else:
            tx = row["adv"] + 0.027
            ha = "left"
        ax.text(
            tx,
            yi + 0.15,
            f"+{delta:.2f}",
            ha=ha,
            va="bottom",
            fontsize=8.7,
            color="#37414C",
            fontweight="bold",
            zorder=5,
        )

    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in rows])
    ax.set_xlim(-0.025, 1.045)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xticks(np.arange(0, 1.01, 0.25))
    ax.set_xlabel("Evasion rate (generated image classified as real)")
    ax.set_title("Per-Detector Evasion Before and Under Attack", loc="left", pad=28)
    polish(ax, grid_axis="x")

    ax.legend(
        handles=[clean_scatter, adv_scatter],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.01, 1.0, 0.12),
        mode="expand",
        ncol=2,
        borderaxespad=0.0,
        handletextpad=0.55,
        columnspacing=1.5,
    )
    foot.text(
        0.0,
        0.45,
        "Dumbbell length is the net attack effect; unattacked evasion reflects detector failure before any adversary.",
        transform=foot.transAxes,
        ha="left",
        va="center",
        fontsize=8.4,
        color=MUTED,
    )

    out = save_png(fig, "fig_coverage.png", dpi=200)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
