"""Shared publication style and detector metadata for the paper figures."""
from pathlib import Path

import matplotlib as mpl

ROOT = Path(__file__).resolve().parents[3]
FIGDIR = ROOT / "paper" / "figures"

# Okabe-Ito colorblind-safe palette.
OI = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "black": "#000000",
}
TEXT = "#20262E"
MUTED = "#5B6470"
GRID = "#E5E8EC"
SPINE = "#9AA2AD"

DETECTOR_LABELS = {
    "indistadv": "indist-adv",
    "indist": "indist",
    "indist2": "indist2",
    "npr": "npr",
    "smogy_swin": "smogy (Swin)",
    "nyuad_3cls": "nyuad (ViT)",
    "ateeqq_siglip": "ateeqq (SigLIP)",
    "hfvit": "hfvit",
    "hemgg": "hemgg",
}

DETECTOR_ORDER = [
    "indistadv",
    "indist",
    "indist2",
    "npr",
    "smogy_swin",
    "nyuad_3cls",
    "ateeqq_siglip",
    "hfvit",
    "hemgg",
]


def apply_style():
    mpl.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": False,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "legend.fontsize": 8.8,
        "legend.frameon": False,
        "lines.solid_capstyle": "round",
        "text.color": TEXT,
        "axes.unicode_minus": False,
    })


def polish(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    ax.tick_params(length=3.5, width=0.8)


def detector_name(key):
    return DETECTOR_LABELS.get(key, key)


def save_png(fig, filename, dpi=200, pad=0.08):
    out = FIGDIR / filename
    fig.savefig(out, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=pad)
    return out
