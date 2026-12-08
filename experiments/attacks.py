"""Adversarial attack suite for AI-image detectors.

All attacks operate on x01: float tensor (B,3,H,W) in [0,1] on GPU.
Target direction: fake -> real (evasion), i.e. minimize prob_fake across detectors.
Loss per detector: softplus(logit) = BCE-with-logits against target 'real'.
"""
import torch
import torch.nn.functional as F


def gaussian_kernel(ksize=5, sigma=1.0, device='cuda'):
    ax = torch.arange(ksize, device=device, dtype=torch.float32) - (ksize - 1) / 2.0
    g = torch.exp(-ax ** 2 / (2 * sigma ** 2))
    k = (g / g.sum())
    k2d = k[:, None] @ k[None, :]
    return k2d.expand(3, 1, ksize, ksize).contiguous()


def di_transform(x, scale_lo=0.8, scale_hi=1.05, max_shift=0.1):
    """Input diversity: random affine scale+translate via grid_sample (differentiable)."""
    B = x.shape[0]
    dev = x.device
    scale = torch.empty(B, device=dev).uniform_(scale_lo, scale_hi)
    tx = torch.empty(B, device=dev).uniform_(-max_shift, max_shift)
    ty = torch.empty(B, device=dev).uniform_(-max_shift, max_shift)
    theta = torch.zeros(B, 2, 3, device=dev)
    theta[:, 0, 0] = scale
    theta[:, 1, 1] = scale
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode='bilinear', padding_mode='reflection', align_corners=False)


def detector_loss(dets, x, weights=None):
    """Mean weighted BCE loss toward 'real' class across ensemble."""
    losses = []
    for i, d in enumerate(dets):
        lg = d.forward_logits(x)
        losses.append(F.softplus(lg).mean())
    if weights is None:
        weights = [1.0] * len(dets)
    loss = sum(w * l for w, l in zip(weights, losses)) / sum(weights)
    return loss, losses


def radial_log_spectrum(x, nbins=64):
    """Mean radial log-|FFT| envelope of a batch (B,3,H,W). Returns (nbins,)."""
    h, w = x.shape[-2:]
    F2 = torch.fft.fftshift(torch.fft.fft2(x.mean(dim=1), norm='ortho'))
    mag = torch.log(F2.abs() + 1e-8)
    cy, cx = h // 2, w // 2
    yy, xx = torch.meshgrid(torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing='ij')
    r = torch.sqrt((yy - cy).float() ** 2 + (xx - cx).float() ** 2)
    rmax = r.max()
    idx = (r / rmax * (nbins - 1)).long()
    out = torch.zeros(nbins, device=x.device)
    cnt = torch.zeros(nbins, device=x.device)
    m = mag.mean(dim=0).flatten()
    i_flat = idx.flatten()
    out.scatter_add_(0, i_flat, m)
    cnt.scatter_add_(0, i_flat, torch.ones_like(m))
    return out / cnt.clamp(min=1)


def spectral_align_loss(x, target_env):
    """L2 between image's radial log-spectrum and the real-image envelope."""
    return ((radial_log_spectrum(x) - target_env) ** 2).mean()


def pgd_attack(x, dets, eps=8 / 255, steps=10, alpha=None, momentum=0.0,
               use_di=False, use_ti=False, weights=None, seed=0,
               spec_target=None, spec_w=0.0):
    """PGD / MI / DI / TI ensemble attack. Returns adversarial images."""
    if alpha is None:
        alpha = eps * 2.0 / max(steps, 1) if steps <= 10 else 2 / 255
    dev = x.device
    torch.manual_seed(seed)
    x0 = x.clone().detach()
    xadv = x0.clone().detach()
    mom = torch.zeros_like(x0)
    kern = gaussian_kernel(device=dev) if use_ti else None

    for step in range(steps):
        xadv = xadv.detach().requires_grad_(True)
        xin = di_transform(xadv) if use_di else xadv
        loss, _ = detector_loss(dets, xin, weights)
        if spec_target is not None and spec_w > 0:
            loss = loss + spec_w * spectral_align_loss(xadv, spec_target)
        grad = torch.autograd.grad(loss, xadv)[0]
        if use_ti:
            grad = F.conv2d(grad, kern, padding=kern.shape[-1] // 2, groups=3)
        gnorm = grad / (grad.abs().mean(dim=(1, 2, 3), keepdim=True) + 1e-12)
        mom = momentum * mom + gnorm
        xadv = xadv.detach() - alpha * mom.sign()
        xadv = torch.clamp(xadv, x0 - eps, x0 + eps)
        xadv = xadv.clamp(0, 1)
    return xadv.detach()


def universal_attack(xs, dets, eps=8 / 255, steps=50, alpha=2 / 255, momentum=0.9,
                     use_di=True, batch=8, seed=0):
    """Image-agnostic universal perturbation trained across the dataset."""
    delta = torch.zeros_like(xs[:1]).requires_grad_(True)
    torch.manual_seed(seed)
    opt_mom = torch.zeros_like(delta)
    for step in range(steps):
        n = 0
        grad_acc = torch.zeros_like(delta)
        for i in range(0, xs.shape[0], batch):
            xb = xs[i:i + batch]
            xin = (xb + delta).clamp(0, 1)
            if use_di:
                xin = di_transform(xin)
            loss, _ = detector_loss(dets, xin)
            grad_acc += torch.autograd.grad(loss, delta, retain_graph=False)[0]
            n += 1
        grad = grad_acc / n
        gnorm = grad / (grad.abs().mean() + 1e-12)
        opt_mom = momentum * opt_mom + gnorm
        with torch.no_grad():
            delta -= alpha * opt_mom.sign()
            delta.clamp_(-eps, eps)
        delta = delta.detach().requires_grad_(True)
    return (xs + delta.detach()).clamp(0, 1), delta.detach()


# ------------------------------------------------ non-adversarial degradations
def jpeg_compress(x, quality=50):
    import io
    from PIL import Image
    import numpy as np
    out = torch.zeros_like(x)
    for i in range(x.shape[0]):
        arr = (x[i].permute(1, 2, 0).cpu().numpy() * 255).astype('uint8')
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format='JPEG', quality=quality)
        buf.seek(0)
        rec = torch.from_numpy(np.asarray(Image.open(buf), dtype='float32') / 255.0)
        out[i] = rec.permute(2, 0, 1).to(x.device)
    return out


def gaussian_blur_t(x, sigma=1.0, ksize=5):
    kern = gaussian_kernel(ksize, sigma, x.device)
    return F.conv2d(x, kern, padding=ksize // 2, groups=3)


def gaussian_noise_t(x, sigma=0.05, seed=0):
    torch.manual_seed(seed)
    return (x + torch.randn_like(x) * sigma).clamp(0, 1)


def downscale_roundtrip(x, frac=0.5):
    h, w = x.shape[-2:]
    small = F.interpolate(x, scale_factor=frac, mode='bilinear', align_corners=False, antialias=True)
    return F.interpolate(small, size=(h, w), mode='bilinear', align_corners=False, antialias=True)
