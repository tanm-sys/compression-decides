"""Rebuild Figure 8: physically motivated camera-noise basis panels."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import MUTED, ROOT, TEXT, apply_style, save_png

SIZE = 256
SEED = 0


def bilinear_demosaic(z, height, width):
    r = z[:, 0].reshape(z.shape[0], 1, height // 2, width // 2)
    g1 = z[:, 1].reshape(z.shape[0], 1, height // 2, width // 2)
    g2 = z[:, 2].reshape(z.shape[0], 1, height // 2, width // 2)
    b = z[:, 3].reshape(z.shape[0], 1, height // 2, width // 2)
    r = F.interpolate(r, size=(height, width), mode="bilinear", align_corners=False)
    g1 = F.interpolate(g1, size=(height, width), mode="bilinear", align_corners=False)
    g2 = F.interpolate(g2, size=(height, width), mode="bilinear", align_corners=False)
    b = F.interpolate(b, size=(height, width), mode="bilinear", align_corners=False)
    return torch.cat([r, (g1 + g2) * 0.5, b], dim=1)


def linearize(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).clamp_min(0).pow(2.4))


def make_basis(x0, seed=SEED):
    _, _, height, width = x0.shape
    gen = torch.Generator(device="cpu").manual_seed(seed)

    z_cfa = torch.randn(2, 4, height // 2, width // 2, generator=gen)
    cfa = bilinear_demosaic(z_cfa, height, width)

    z_ccm = torch.randn(1, 4, height // 2, width // 2, generator=gen)
    n = bilinear_demosaic(z_ccm, height, width)
    ccm_matrix = torch.tensor([
        [1.6, -0.4, -0.2],
        [-0.3, 1.5, -0.2],
        [-0.2, -0.4, 1.7],
    ])
    ccm = torch.einsum("ij,bjhw->bihw", ccm_matrix, n)

    x_lin = linearize(x0.clamp(1e-4, 1 - 1e-4))
    shot_gen = torch.Generator(device="cpu").manual_seed(7 + seed)
    shot = torch.sqrt(x_lin.clamp_min(1e-4)) * torch.randn(x0.shape, generator=shot_gen)

    k_lo = torch.randn(1, 1, height // 8, width // 8, generator=gen)
    prnu = F.interpolate(k_lo, size=(height, width), mode="bicubic", align_corners=False)
    prnu = prnu / prnu.std().clamp_min(1e-6) * 0.01
    prnu = prnu.expand(1, 3, height, width)

    row = torch.randn(1, 3, height, 1, generator=gen).expand(1, 3, height, width) * 0.001

    lo = torch.randn(2, 3, height // 16, width // 16, generator=gen)
    low = F.interpolate(lo, size=(height, width), mode="bicubic", align_corners=False)

    return {
        "cfa": cfa[0],
        "ccm": ccm[0],
        "shot": shot[0],
        "prnu": prnu[0],
        "row": row[0],
        "low": low[0],
    }


def display_normalize(v):
    arr = v.detach().cpu().numpy()
    if arr.ndim == 3:
        arr = np.transpose(arr, (1, 2, 0))
    scale = 6.0 * arr.std()
    if not np.isfinite(scale) or scale <= 0:
        scale = np.max(np.abs(arr)) or 1.0
    return np.clip(0.5 + arr / scale, 0.0, 1.0)


def main():
    apply_style()
    image_path = ROOT / "data" / "ai" / "ai_0081.png"
    im = Image.open(image_path).convert("RGB").resize((SIZE, SIZE), Image.Resampling.BICUBIC)
    x0 = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)[None]
    basis = make_basis(x0)

    panels = [
        ("cfa", "(a) Bayer/CFA field", "demosaiced, period-2"),
        ("ccm", "(b) CCM-mixed noise", "camera cross-channel correlation"),
        ("shot", "(c) Shot noise", "linear-light, heteroscedastic"),
        ("prnu", "(d) Fresh PRNU-like gain field", "multiplicative"),
        ("row", "(e) Row noise", "readout electronics"),
        ("low", "(f) Low-frequency field", "vignetting residue"),
    ]

    fig = plt.figure(figsize=(9.0, 6.8), layout="constrained")
    gs = fig.add_gridspec(3, 3, height_ratios=[1.0, 1.0, 0.12], hspace=0.12, wspace=0.045)
    axes = [fig.add_subplot(gs[i // 3, i % 3]) for i in range(6)]
    for ax, (key, title, subtitle) in zip(axes, panels):
        arr = display_normalize(basis[key])
        ax.imshow(arr, interpolation="nearest")
        ax.set_title(f"{title}\n{subtitle}", fontsize=9.7, pad=6, color=TEXT)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    note = fig.add_subplot(gs[2, :])
    note.axis("off")
    note.text(
        0.5,
        0.55,
        "Display-normalized independently per panel; mid-gray = zero; amplitudes are not comparable across panels.",
        transform=note.transAxes,
        ha="center",
        va="center",
        fontsize=8.8,
        color=MUTED,
    )

    out = save_png(fig, "fig_basis.png", dpi=200, pad=0.06)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
