"""Query-based black-box attack (NES / finite-difference gradient estimation).

Threat model: attacker can only query detector's p_fake score — no weights, no surrogate.
Noise is injected in a low-dimensional 64x64 basis and upsampled (Bandits-style
dimensionality reduction) to make queries efficient.
"""
import torch
import torch.nn.functional as F


def nes_attack(x, det, eps=8 / 255, steps=40, n_samples=20, sigma=0.05,
               alpha=None, seed=0):
    """x: (B,3,H,W) in [0,1]. det: single detector (score oracle).
    Minimizes det.prob_fake via estimated gradients."""
    torch.manual_seed(seed)
    dev = x.device
    if alpha is None:
        alpha = eps * 1.5 / max(steps, 1)
    x0 = x.detach().clone()
    xadv = x0.clone()
    lores = 64  # low-dim search space
    B = x.shape[0]
    for step in range(steps):
        grad_est = torch.zeros_like(xadv)
        for _ in range(n_samples):
            u = torch.randn(B, 3, lores, lores, device=dev)
            u = F.interpolate(u, size=xadv.shape[-2:], mode='bilinear', align_corners=False)
            u = u / (u.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-12)
            xp = (xadv + sigma * u).clamp(0, 1)
            xm = (xadv - sigma * u).clamp(0, 1)
            with torch.no_grad():
                lp = det.prob_fake(xp).mean()
                lm = det.prob_fake(xm).mean()
            grad_est += ((lp - lm) / (2 * sigma)) * u
        grad_est /= n_samples
        xadv = xadv - alpha * grad_est.sign()
        xadv = torch.clamp(xadv, x0 - eps, x0 + eps).clamp(0, 1)
        if step % 10 == 0:
            with torch.no_grad():
                cur = det.prob_fake(xadv).mean().item()
            print(f'  nes step {step} mean_prob_fake={cur:.3f}', flush=True)
    return xadv.detach()


def nes_eval(fake_x, det, eps, steps=40, n_samples=20, batch=4):
    """Run NES over the dataset in batches."""
    outs = []
    for i in range(0, fake_x.shape[0], batch):
        xb = fake_x[i:i + batch]
        outs.append(nes_attack(xb, det, eps=eps, steps=steps,
                               n_samples=n_samples, seed=i))
        print(f'nes batch {i}/{fake_x.shape[0]}', flush=True)
    return torch.cat(outs)
