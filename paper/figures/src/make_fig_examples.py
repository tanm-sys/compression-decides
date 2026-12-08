"""Rebuild Figure 5: original, attacked, and amplified-delta example grid."""
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MUTED, ROOT, TEXT, apply_style, save_png

# These indexes were selected because their source images contain no
# watermark-like or garbled corner text.
SELECTED = [1, 2, 16]
SIZE = 256


def load_pair(index):
    orig_path = ROOT / "data" / "ai" / f"ai_{80 + index:04d}.png"
    adv_path = ROOT / "results" / "imperc_v1" / "adv" / f"adv_{index:03d}.png"
    orig_img = Image.open(orig_path).convert("RGB").resize((SIZE, SIZE), Image.Resampling.BICUBIC)
    adv_img = Image.open(adv_path).convert("RGB")
    orig = np.asarray(orig_img, dtype=np.float32) / 255.0
    adv = np.asarray(adv_img, dtype=np.float32) / 255.0
    return orig, adv


def lpips_vgg(net, orig, adv):
    x = torch.from_numpy(orig).permute(2, 0, 1)[None]
    y = torch.from_numpy(adv).permute(2, 0, 1)[None]
    with torch.no_grad():
        return float(net(x * 2 - 1, y * 2 - 1).mean())


def main():
    apply_style()
    import lpips

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = lpips.LPIPS(net="vgg", verbose=False)

    pairs = [load_pair(i) for i in SELECTED]
    metrics = []
    for orig, adv in pairs:
        linf = float(np.max(np.abs(adv - orig)) * 255.0)
        lp = lpips_vgg(net, orig, adv)
        metrics.append((linf, lp))

    fig = plt.figure(figsize=(7.8, 8.15), layout="constrained")
    gs = fig.add_gridspec(
        4,
        3,
        height_ratios=[1.0, 1.0, 1.0, 0.11],
        hspace=0.055,
        wspace=0.035,
    )
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(3)])

    row_labels = ["Original", "Attacked", "Δ × 12"]
    for c, (orig, adv) in enumerate(pairs):
        delta = np.clip((adv - orig) * 12.0 + 0.5, 0.0, 1.0)
        panels = [orig, adv, delta]
        for r, panel in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(panel, interpolation="bilinear")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        linf, lp = metrics[c]
        axes[0, c].set_title(
            f"Example {c + 1}\n$\\epsilon_\\infty$ = {int(round(linf))}/255\nLPIPS-VGG = {lp:.4f}",
            fontsize=9.4,
            pad=7,
            color=TEXT,
        )

    for r, label in enumerate(row_labels):
        axes[r, 0].text(
            -0.09,
            0.5,
            label,
            transform=axes[r, 0].transAxes,
            rotation=90,
            ha="right",
            va="center",
            fontsize=10,
            fontweight="bold",
            color=TEXT,
        )

    cap = fig.add_subplot(gs[3, :])
    cap.axis("off")
    cap.text(
        0.5,
        0.56,
        "perturbation amplified ×12, mid-gray = zero",
        transform=cap.transAxes,
        ha="center",
        va="center",
        fontsize=9.2,
        color=TEXT,
    )
    cap.text(
        0.5,
        0.08,
        "Originals are resized to 256 × 256 with bicubic resampling, matching the attack evaluation.",
        transform=cap.transAxes,
        ha="center",
        va="center",
        fontsize=8.1,
        color=MUTED,
    )

    out = save_png(fig, "fig_examples.png", dpi=200, pad=0.06)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
