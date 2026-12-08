"""Perceptually-constrained universal evasion attack.

Variant family for the autoresearch loop. Key idea: per-image adaptive
early stopping - most images need only a few steps to drop every
surrogate below the fake threshold; running a fixed 16-20 steps wastes
perturbation budget on already-broken images (costing LPIPS for free).
"""
import sys, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))

import os
DEV = os.environ.get('EVASION_DEVICE', 'cuda' if __import__('torch').cuda.is_available() else 'cpu') if torch.cuda.is_available() else 'cpu'



_LUMA_Q = None
_CHROMA_Q = None


def _jpeg_tables(device):
    global _LUMA_Q, _CHROMA_Q
    if _LUMA_Q is None:
        l = torch.tensor([
            16, 11, 10, 16, 24, 40, 51, 61,
            12, 12, 14, 19, 26, 58, 60, 55,
            14, 13, 16, 24, 40, 57, 69, 56,
            14, 17, 22, 29, 51, 87, 80, 62,
            18, 22, 37, 56, 68, 109, 103, 77,
            24, 35, 55, 64, 81, 104, 113, 92,
            49, 64, 78, 87, 103, 121, 120, 101,
            72, 92, 95, 98, 112, 100, 103, 99], dtype=torch.float32)
        c = torch.tensor([
            17, 18, 24, 47, 99, 99, 99, 99,
            18, 21, 26, 66, 99, 99, 99, 99,
            24, 26, 56, 99, 99, 99, 99, 99,
            47, 66, 99, 99, 99, 99, 99, 99,
            99, 99, 99, 99, 99, 99, 99, 99,
            99, 99, 99, 99, 99, 99, 99, 99,
            99, 99, 99, 99, 99, 99, 99, 99,
            99, 99, 99, 99, 99, 99, 99, 99], dtype=torch.float32)
        _LUMA_Q = l.view(8, 8).to(device)
        _CHROMA_Q = c.view(8, 8).to(device)
    return _LUMA_Q, _CHROMA_Q


def _qf_scale(q):
    return 5000 / q if q < 50 else 200 - 2 * q


def _rgb2yuv(x):
    m = torch.tensor([[0.299, 0.587, 0.114],
                      [-0.168736, -0.331264, 0.5],
                      [0.5, -0.418688, -0.081312]], device=x.device)
    y = torch.einsum('ij,bjhw->bihw', m, x)
    return torch.stack([y[:, 0], y[:, 1] + 0.5, y[:, 2] + 0.5], dim=1)


def _yuv2rgb(x):
    m = torch.tensor([[1.0, 0.0, 1.402],
                      [1.0, -0.344136, -0.714136],
                      [1.0, 1.772, 0.0]], device=x.device)
    y = torch.einsum('ij,bjhw->bihw', m, torch.stack(
        [x[:, 0], x[:, 1] - 0.5, x[:, 2] - 0.5], dim=1))
    return y


def _dct8(x):
    # x: [..., 8, 8] -> orthonormal 2D DCT-II
    n = 8
    k = torch.arange(n, device=x.device, dtype=x.dtype)
    C = torch.cos((2 * k[None, :] + 1) * k[:, None] * torch.pi / (2 * n)) * torch.sqrt(
        torch.where(k[:, None] == 0, torch.tensor(1. / n, device=x.device), torch.tensor(2. / n, device=x.device)))
    return torch.einsum('ij,...jk,lk->...il', C, x, C)


def _idct8(x):
    n = 8
    k = torch.arange(n, device=x.device, dtype=x.dtype)
    C = torch.cos((2 * k[None, :] + 1) * k[:, None] * torch.pi / (2 * n)) * torch.sqrt(
        torch.where(k[:, None] == 0, torch.tensor(1. / n, device=x.device), torch.tensor(2. / n, device=x.device)))
    return torch.einsum('ji,...jk,kl->...il', C, x, C)


def _blocks(x, bs=8):
    # [B,C,H,W] -> [B,C,h/8,w/8,8,8]
    B, C, H, W = x.shape
    x = x.view(B, C, H // bs, bs, W // bs, bs).permute(0, 1, 2, 4, 3, 5)
    return x


def _unblocks(x, B, C, H, W):
    return x.permute(0, 1, 2, 4, 3, 5).reshape(B, C, H, W)


def diff_jpeg(x01, q=85):
    """Differentiable JPEG: DCT -> quantize (STE) -> dequantize -> IDCT.

    Gradient flows through the round() via straight-through estimator.
    No chroma subsampling (keeps it simple, still quantizes chroma harder).
    """
    lq, cq = _jpeg_tables(x01.device)
    s = _qf_scale(q) / 100
    lq = (lq * s).clamp(1, 255)
    cq = (cq * s).clamp(1, 255)
    B, C, H, W = x01.shape
    yuv = _rgb2yuv(x01.clamp(0, 1))
    blk = _blocks(yuv)
    d = _dct8(blk - 0.5)
    table = torch.stack([lq, cq, cq]).view(1, 3, 1, 1, 8, 8)
    # STE quantize
    d_q = d / table
    d_q = d_q + (d_q.round() - d_q).detach()
    d_rec = d_q * table
    rec = _idct8(d_rec) + 0.5
    yuv_rec = _unblocks(rec, B, 3, H, W)
    return _yuv2rgb(yuv_rec).clamp(0, 1)



def _band_mask(H, W, lo, hi, soft=0.05, device='cpu'):
    """Smooth radial band-pass in normalized frequency (0=DC, 1=Nyquist)."""
    fy = torch.fft.fftfreq(H, device=device).view(-1, 1)
    fx = torch.fft.fftfreq(W, device=device).view(1, -1)
    f = torch.sqrt(fy * fy + fx * fx) * 2  # ~0..1 normalized
    lo_t = torch.sigmoid((f - lo) / soft)
    hi_t = torch.sigmoid((hi - f) / soft)
    return lo_t * hi_t


def band_project(delta, lo=0.15, hi=0.6):
    """Project a pixel-space delta onto the mid-frequency band via FFT mask."""
    m = _band_mask(delta.shape[2], delta.shape[3], lo, hi, device=delta.device)
    Fd = torch.fft.fft2(delta)
    return torch.fft.ifft2(Fd * m[None, None]).real

_lpips_cache = {}


def _get_lpips(device):
    if device not in _lpips_cache:
        import lpips
        net = lpips.LPIPS(net='alex', verbose=False).to(device)
        for p in net.parameters():
            p.requires_grad_(False)
        net.eval()
        _lpips_cache[device] = net
    return _lpips_cache[device]


@torch.no_grad()
def _all_fooled(surrogates, adv, thresh):
    if not surrogates:
        return True
    worst = 0.0
    for s in surrogates:
        pf = s.prob_fake(adv).max().item()
        worst = max(worst, pf)
    return worst < thresh


def stealth_attack(x, surrogates=None, a_real=None, a_fake=None,
                   clip_model=None, eps=8 / 255, max_steps=20, alpha=1.5 / 255,
                   momentum=1.0, lam_anchor=5.0, thresh=0.1, check_every=2,
                   device=DEV, verbose=False):
    """MI-FGSM with per-image early stopping.

    Descends the same composite loss as universal_attack (minimization:
    -log(1-pf) per surrogate + lam * CLIP anchor pull-to-real) but stops
    once every surrogate's fake-probability falls below `thresh`.
    """
    from universal import anchor_loss, get_clip, build_anchors
    x = x.to(device)
    x0 = x.clone()
    if surrogates:
        for s in surrogates:
            for p in s.parameters():
                p.requires_grad_(False)
    if clip_model is None:
        clip_model = get_clip(device)
    if a_real is None or a_fake is None:
        a_real, a_fake = build_anchors(device)
    adv = x0.clone()
    g = torch.zeros_like(x)
    steps_used = max_steps
    for i in range(max_steps):
        # early-stop check before spending gradient steps
        if i % check_every == 0 and _all_fooled(surrogates, adv, thresh):
            steps_used = i
            break
        grad = torch.zeros_like(x)
        terms = []
        if surrogates:
            for s in surrogates:
                adv.requires_grad_(True)
                pf = s.prob_fake(adv)
                l = -torch.log(1 - pf.clamp(max=1 - 1e-6)).mean()
                terms.append(torch.autograd.grad(l, adv)[0].detach())
        if a_real is not None:
            adv.requires_grad_(True)
            la = anchor_loss(clip_model, adv, a_real, a_fake)
            terms.append(lam_anchor * torch.autograd.grad(la, adv)[0].detach())
        for t in terms:
            flat = t.flatten(1)
            denom = flat.abs().sum(1, keepdim=True).clamp_min(1e-12)
            grad += (flat / denom).view_as(t)
        grad = F.normalize(grad.flatten(1), p=1, dim=1).reshape(grad.shape)
        g = momentum * g + grad
        adv = adv.detach() - alpha * g.sign()
        adv = torch.clamp(x0 + torch.clamp(adv - x0, -eps, eps), 0, 1)
        torch.cuda.empty_cache()
        if verbose:
            print(f'  step {i}', flush=True)
    else:
        steps_used = max_steps
    stealth_attack.last_steps = getattr(stealth_attack, 'last_steps', [])
    stealth_attack.last_steps.append(steps_used)
    return adv.detach()


def minnorm_attack(x, surrogates=None, a_real=None, a_fake=None,
                   clip_model=None, eps=8 / 255, max_steps=60, alpha0=2 / 255,
                   momentum=1.0, lam_anchor=5.0, thresh=0.15, gamma=0.05,
                   lam_lpips=0.0, jpeg_qs=(), band=(), delta_ds=1,
                   device=DEV, verbose=False):
    """FMN-style minimum-norm attack: adaptive per-image epsilon.

    Shrink epsilon when the image evades all surrogates, grow when it
    doesn't; keep the best-so-far (evading AND smallest L-inf drift).
    Same composite descent loss as stealth_attack.
    """
    import math
    from universal import anchor_loss, get_clip, build_anchors
    x = x.to(device)
    x0 = x.clone()
    if surrogates:
        for s in surrogates:
            for p in s.parameters():
                p.requires_grad_(False)
    if clip_model is None:
        clip_model = get_clip(device)
    if a_real is None or a_fake is None:
        a_real, a_fake = build_anchors(device)

    # low-res delta field upsampled to full res (delta_ds>1): band-limits the
    # perturbation, survives resizing, native-resolution output, less memory
    if delta_ds > 1:
        w = torch.zeros(x0.shape[0], 3, x0.shape[2] // delta_ds,
                        x0.shape[3] // delta_ds, device=device)
    else:
        w = None
    adv = x0.clone()
    best_adv, best_norm = None, float('inf')
    eps_t = eps
    g = torch.zeros_like(w if w is not None else x)
    fooled_any = False
    for i in range(max_steps):
        with torch.no_grad():
            worst = max(s.prob_fake(adv).max().item() for s in surrogates) if surrogates else 1.0
            for q in jpeg_qs:
                adv_j = diff_jpeg(adv, q)
                worst = max(worst, max(s.prob_fake(adv_j).max().item() for s in surrogates))
            fooled = worst < thresh
            norm = float((adv - x0).abs().max())
        if fooled:
            fooled_any = True
            if norm < best_norm:
                best_norm = norm
                best_adv = adv.clone()
            eps_t *= (1 - gamma)
        else:
            eps_t *= (1 + gamma)
        eps_t = max(1 / 255, min(eps_t, eps))

        grad = torch.zeros_like(x)
        terms = []
        views = [adv]
        if jpeg_qs:
            views += [diff_jpeg(adv, q) for q in jpeg_qs]
        if surrogates:
            for s in surrogates:
                for v in views:
                    v = v.detach().requires_grad_(False)
                    adv_v = v.requires_grad_(True)
                    pf = s.prob_fake(adv_v)
                    l = -torch.log(1 - pf.clamp(max=1 - 1e-6)).mean()
                    gv = torch.autograd.grad(l, adv_v)[0].detach()
                    if v is adv:
                        terms.append(gv)
                    else:
                        # map gradient back through jpeg STE: diff_jpeg is ~identity
                        # for gradient purposes (quantize STE passes grad through)
                        terms.append(gv)
        if a_real is not None:
            adv.requires_grad_(True)
            la = anchor_loss(clip_model, adv, a_real, a_fake)
            terms.append(lam_anchor * torch.autograd.grad(la, adv)[0].detach())
        if lam_lpips > 0:
            adv.requires_grad_(True)
            lpnet = _get_lpips(device)
            lp = lpnet(adv * 2 - 1, x0 * 2 - 1).mean()
            terms.append(lam_lpips * torch.autograd.grad(lp, adv)[0].detach())
        for t in terms:
            flat = t.flatten(1)
            denom = flat.abs().sum(1, keepdim=True).clamp_min(1e-12)
            grad += (flat / denom).view_as(t)
        grad = F.normalize(grad.flatten(1), p=1, dim=1).reshape(grad.shape)
        # cosine-decayed step size
        a_t = alpha0 * 0.5 * (1 + math.cos(i / max_steps * math.pi))
        if w is not None:
            # project full-res gradient onto low-res delta grid
            gw = F.avg_pool2d(grad, delta_ds)
            gw = F.normalize(gw.flatten(1), p=1, dim=1).reshape(gw.shape)
            g = momentum * g + gw
            w = (w - a_t * g.sign()).detach()
            delta = F.interpolate(w, size=(x0.shape[2], x0.shape[3]),
                                  mode='bilinear', align_corners=False)
            n = delta.flatten(1).abs().max(1).values.clamp_min(1e-8)
            scale = (eps_t / n).clamp(max=1.0)
            w = w * scale[:, None, None, None]
            adv = (x0 + F.interpolate(w, size=(x0.shape[2], x0.shape[3]),
                                      mode='bilinear', align_corners=False)).clamp(0, 1)
        else:
            g = momentum * g + grad
            adv = adv.detach() - a_t * g.sign()
            if band:
                adv = x0 + band_project(adv - x0, lo=band[0], hi=band[1])
            adv = torch.clamp(x0 + torch.clamp(adv - x0, -eps_t, eps_t), 0, 1)
        torch.cuda.empty_cache()
        if verbose:
            print(f'  step {i} eps_t={eps_t:.4f} worst={worst:.3f}', flush=True)

    out = best_adv if best_adv is not None else adv
    minnorm_attack.last_norms = getattr(minnorm_attack, 'last_norms', [])
    minnorm_attack.last_norms.append(best_norm if best_adv is not None else float((out - x0).abs().max()))
    minnorm_attack.last_fooled = getattr(minnorm_attack, 'last_fooled', [])
    minnorm_attack.last_fooled.append(bool(fooled_any))
    return out.detach()


def jnd_mask(x01, floor=0.15):
    """Per-pixel Just-Noticeable-Difference mask (Yang model, AdvJND).

    Combines luminance adaptation (dark/bright tolerate more) with
    contrast masking (textured regions tolerate much more). Returns a
    [0..1]-ish multiplier map; floor keeps some budget everywhere.
    """
    # luminance adaptation
    gray = (0.299 * x01[:, 0:1] + 0.587 * x01[:, 1:2] + 0.114 * x01[:, 2:3])
    bg = F.avg_pool2d(gray, 5, stride=1, padding=2)
    la = torch.where(bg <= 0.5, 17 * (1 - bg / 0.5) + 0.01, 0.03 * (bg - 0.5) + 0.01)
    # contrast masking via gradient magnitude (4-dir max)
    kx = torch.tensor([[[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]]], device=x01.device, dtype=x01.dtype) / 4
    ky = kx.transpose(-1, -2)
    gx = F.conv2d(gray, kx, padding=1).abs()
    gy = F.conv2d(gray, ky, padding=1).abs()
    gmax = torch.maximum(gx, gy)
    cm = 0.117 * gmax * (1 - torch.sqrt((gmax / 2.33).clamp(0, 1))) + 0.25
    jnd = (la + cm - 0.3 * torch.minimum(la, cm)).clamp_min(0.02)
    # normalize to [floor, 1]
    jnd = jnd / jnd.amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
    return floor + (1 - floor) * jnd


def masked_minnorm_attack(x, surrogates=None, a_real=None, a_fake=None,
                          clip_model=None, eps=12 / 255, max_steps=60,
                          alpha0=2 / 255, momentum=1.0, lam_anchor=5.0,
                          thresh=0.15, gamma=0.05, jnd_floor=0.15,
                          chroma_w=0.0, device=DEV, verbose=False):
    """minnorm + JND spatial mask: per-pixel epsilon budget.

    The L-inf bound becomes per-pixel: eps * jnd_map, so textured/edge
    regions get full budget while flat regions are barely perturbed.
    chroma_w > 0 additionally down-weights luma perturbation (chroma
    channels are less visible) applied via YCbCr weighting.
    """
    import math
    from universal import anchor_loss, get_clip, build_anchors
    x = x.to(device)
    x0 = x.clone()
    if surrogates:
        for s in surrogates:
            for p in s.parameters():
                p.requires_grad_(False)
    if clip_model is None:
        clip_model = get_clip(device)
    if a_real is None or a_fake is None:
        a_real, a_fake = build_anchors(device)

    emap = eps * jnd_mask(x0, floor=jnd_floor)
    if chroma_w > 0:
        # YCbCr weights: perturb less in luma channel
        w = torch.tensor([1 - chroma_w, 1.0, 1.0], device=device).view(1, 3, 1, 1)
        # transform emap to ycbcr space, weight, back -- approximate via
        # per-channel scaling since mask is per-pixel anyway
        emap = emap.expand(-1, 3, -1, -1) * w
    else:
        emap = emap.expand(-1, 3, -1, -1)

    adv = x0.clone()
    best_adv, best_norm = None, float('inf')
    eps_t = 1.0  # multiplier on emap
    g = torch.zeros_like(x)
    fooled_any = False
    for i in range(max_steps):
        with torch.no_grad():
            worst = max(s.prob_fake(adv).max().item() for s in surrogates) if surrogates else 1.0
            fooled = worst < thresh
            norm = float((adv - x0).abs().max())
        if fooled:
            fooled_any = True
            if norm < best_norm:
                best_norm = norm
                best_adv = adv.clone()
            eps_t *= (1 - gamma)
        else:
            eps_t *= (1 + gamma)
        eps_t = max(1 / 255 / float(emap.mean()), min(eps_t, 1.0))

        grad = torch.zeros_like(x)
        terms = []
        if surrogates:
            for s in surrogates:
                adv.requires_grad_(True)
                pf = s.prob_fake(adv)
                l = -torch.log(1 - pf.clamp(max=1 - 1e-6)).mean()
                terms.append(torch.autograd.grad(l, adv)[0].detach())
        if a_real is not None:
            adv.requires_grad_(True)
            la = anchor_loss(clip_model, adv, a_real, a_fake)
            terms.append(lam_anchor * torch.autograd.grad(la, adv)[0].detach())
        for t in terms:
            flat = t.flatten(1)
            denom = flat.abs().sum(1, keepdim=True).clamp_min(1e-12)
            grad += (flat / denom).view_as(t)
        grad = F.normalize(grad.flatten(1), p=1, dim=1).reshape(grad.shape)
        g = momentum * g + grad
        a_t = alpha0 * 0.5 * (1 + math.cos(i / max_steps * math.pi))
        # masked sign update: scale by per-pixel budget map
        step = a_t * g.sign() * (emap / emap.mean())
        adv = adv.detach() - step
        delta = torch.clamp(adv - x0, -eps_t * emap, eps_t * emap)
        adv = torch.clamp(x0 + delta, 0, 1)
        torch.cuda.empty_cache()
        if verbose:
            print(f'  step {i} eps_t={eps_t:.3f} worst={worst:.3f}', flush=True)

    out = best_adv if best_adv is not None else adv
    masked_minnorm_attack.last_norms = getattr(masked_minnorm_attack, 'last_norms', [])
    masked_minnorm_attack.last_norms.append(
        best_norm if best_adv is not None else float((out - x0).abs().max()))
    return out.detach()

def _noise_basis(x0, n_res=32, device=DEV):
    """Camera-physics noise basis: real-photo wavelet residuals, Bayer/CFA
    field, shot-noise field, fixed Gaussian read-noise fields."""
    import numpy as np
    from PIL import Image
    from pathlib import Path
    B, C, H, W = x0.shape
    parts = {}
    k1 = torch.tensor([1., 4., 6., 4., 1.], device=device)
    k2 = (k1[:, None] * k1[None, :]) / 256.
    kern = k2.expand(3, 1, 5, 5)
    files_r = sorted(Path(os.environ.get('EVASION_ROOT', Path(__file__).resolve().parent.parent)) / 'data/real'.glob('*.jpg'))[:n_res]
    res = []
    for f in files_r:
        im = Image.open(f).convert('RGB').resize((W, H), Image.BICUBIC)
        t = torch.from_numpy(np.asarray(im, dtype='float32') / 255.).permute(2, 0, 1)[None].to(device)
        res.append(t - F.conv2d(t, kern, padding=2, groups=3))
    parts['residuals'] = torch.cat(res)  # [n_res,3,H,W]
    yy, xx = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
    bayer = (((yy % 2) * 2 - 1) * ((xx % 2) * 2 - 1)).float()[None, None].expand(1, 3, H, W)
    parts['bayer'] = bayer
    gen = torch.Generator(device=device).manual_seed(1234)
    parts['shot'] = torch.sqrt(x0.clamp_min(1e-4)) * torch.randn(x0.shape, device=device, generator=gen)
    parts['gauss'] = torch.randn(4, 3, H, W, device=device, generator=gen)
    return parts


def noise_basis_attack(x, surrogates=None, a_real=None, a_fake=None,
                       clip_model=None, eps=12 / 255, max_steps=60,
                       alpha0=0.02, momentum=1.0, lam_anchor=5.0,
                       thresh=0.4, gamma=0.12, n_res=32,
                       device=DEV, verbose=False):
    """Evasion via camera-noise parameterization.

    The adversarial delta lives in a camera-physics subspace:
        delta = residuals @ w_res + bayer * w_b + shot * w_s + gauss @ w_g
    Optimize coefficient vector w instead of pixels, so the attack signal
    IS camera noise. Same minnorm adaptive-epsilon + keep-best loop.
    """
    import math
    from universal import anchor_loss, get_clip, build_anchors
    x = x.to(device)
    x0 = x.clone()
    B = x0.shape[0]
    if surrogates:
        for s in surrogates:
            for p in s.parameters():
                p.requires_grad_(False)
    if clip_model is None:
        clip_model = get_clip(device)
    if a_real is None or a_fake is None:
        a_real, a_fake = build_anchors(device)
    parts = _noise_basis(x0, n_res=n_res, device=device)
    nr = parts['residuals'].shape[0]

    wv = {
        'm_res': torch.zeros(B, nr, device=device),
        'm_b': torch.zeros(B, 3, 32, 32, device=device),
        'm_s': torch.zeros(B, 3, 32, 32, device=device),
        'm_g': torch.zeros(B, parts['gauss'].shape[0], device=device),
        'm_px': torch.zeros(B, 3, x0.shape[2], x0.shape[3], device=device),
    }
    g_w = {k: torch.zeros_like(v) for k, v in wv.items()}
    H, W = x0.shape[2], x0.shape[3]

    def _upsample(m):
        return F.interpolate(m, size=(H, W), mode='bilinear', align_corners=False)

    def make_delta(m_res, m_b, m_s, m_g, m_px):
        # residual field: scalar weights per real-photo residual channel
        d = torch.einsum('bk,kchw->bchw', m_res, parts['residuals'])
        # bayer: per-channel dense modulation map
        d = d + parts['bayer'] * _upsample(m_b)
        # shot noise: per-channel dense modulation
        d = d + parts['shot'] * _upsample(m_s)
        # gaussian read-noise: scalar weights
        d = d + torch.einsum('bk,kchw->bchw', m_g, parts['gauss'])
        d = d + m_px
        return d

    eps_t = eps
    best_adv, best_norm = None, float('inf')
    for i in range(max_steps):
        d0 = make_delta(wv['m_res'], wv['m_b'], wv['m_s'], wv['m_g'], wv['m_px'])
        adv = (x0 + d0).clamp(0, 1)
        with torch.no_grad():
            worst = max(s.prob_fake(adv).max().item() for s in surrogates) if surrogates else 1.0
            fooled = worst < thresh
            norm = float((adv - x0).abs().max())
        if fooled and norm < best_norm:
            best_norm = norm
            best_adv = adv.clone()
        eps_t *= (1 - gamma) if fooled else (1 + gamma)
        eps_t = max(1 / 255, min(eps_t, eps))

        # accumulate projected gradients over composite loss
        grad_acc = {k: torch.zeros_like(v) for k, v in wv.items()}

        def project(gd):
            grad_acc['m_res'] += torch.einsum('bchw,kchw->bk', gd, parts['residuals'])
            grad_acc['m_b'] += F.interpolate(gd * parts['bayer'], size=(32, 32), mode='bilinear', align_corners=False)
            grad_acc['m_s'] += F.interpolate(gd * parts['shot'], size=(32, 32), mode='bilinear', align_corners=False)
            grad_acc['m_g'] += torch.einsum('bchw,kchw->bk', gd, parts['gauss'])
            grad_acc['m_px'] += gd

        for s in surrogates or []:
            d = make_delta(wv['m_res'], wv['m_b'], wv['m_s'], wv['m_g'], wv['m_px']).requires_grad_(True)
            pf = s.prob_fake((x0 + d).clamp(0, 1))
            l = -torch.log(1 - pf.clamp(max=1 - 1e-6)).mean()
            project(torch.autograd.grad(l, d)[0].detach())
        if a_real is not None:
            d = make_delta(wv['m_res'], wv['m_b'], wv['m_s'], wv['m_g'], wv['m_px']).requires_grad_(True)
            la = lam_anchor * anchor_loss(clip_model, (x0 + d).clamp(0, 1), a_real, a_fake)
            project(torch.autograd.grad(la, d)[0].detach())

        a_t = alpha0 * 0.5 * (1 + math.cos(i / max_steps * math.pi))
        for k, v in wv.items():
            ga = grad_acc[k].reshape(grad_acc[k].shape[0], -1)
            gn = (ga / ga.abs().sum(1, keepdim=True).clamp_min(1e-12)).reshape(grad_acc[k].shape)
            g_w[k] = momentum * g_w[k] + gn
            wv[k] = (v - a_t * g_w[k].sign()).detach()
        # bound delta to eps_t by uniform rescaling of coefficients
        d = make_delta(wv['m_res'], wv['m_b'], wv['m_s'], wv['m_g'], wv['m_px'])
        n = d.flatten(1).abs().max(1).values.clamp_min(1e-8)
        scale = (eps_t / n).clamp(max=1.0)
        wv['m_res'] = wv['m_res'] * scale[:, None]
        wv['m_b'] = wv['m_b'] * scale[:, None, None, None]
        wv['m_s'] = wv['m_s'] * scale[:, None, None, None]
        wv['m_g'] = wv['m_g'] * scale[:, None]
        wv['m_px'] = wv['m_px'] * scale[:, None, None, None]
        torch.cuda.empty_cache()
        if verbose:
            print(f'  step {i} eps_t={eps_t:.4f} worst={worst:.3f}', flush=True)

    out = best_adv if best_adv is not None else (
        x0 + make_delta(wv['m_res'], wv['m_b'], wv['m_s'], wv['m_g'], wv['m_px'])).clamp(0, 1)
    noise_basis_attack.last_norms = getattr(noise_basis_attack, 'last_norms', [])
    noise_basis_attack.last_norms.append(
        best_norm if best_adv is not None else float((out - x0).abs().max()))
    return out.detach()


def _bilinear_demosaic(z, H, W):
    """Demosaic [4,H/2,W/2] Bayer planes -> [3,H,W] RGB via bilinear interp.

    RGGB: z[0]=R, z[1]=G(in red rows), z[2]=G(in blue rows), z[3]=B.
    Linear op -> differentiable. Produces real period-2 CFA correlation.
    """
    B_ = z.shape[0]
    r = z[:, 0].reshape(B_, 1, H // 2, W // 2)
    g1 = z[:, 1].reshape(B_, 1, H // 2, W // 2)
    g2 = z[:, 2].reshape(B_, 1, H // 2, W // 2)
    b = z[:, 3].reshape(B_, 1, H // 2, W // 2)
    r = F.interpolate(r, size=(H, W), mode='bilinear', align_corners=False)
    g1 = F.interpolate(g1, size=(H, W), mode='bilinear', align_corners=False)
    g2 = F.interpolate(g2, size=(H, W), mode='bilinear', align_corners=False)
    b = F.interpolate(b, size=(H, W), mode='bilinear', align_corners=False)
    g = (g1 + g2) * 0.5
    return torch.cat([r, g, b], dim=1)


def _physics_noise_basis(x0, device=DEV, seed=0):
    """Physically-correct camera noise basis (agent-B spec).

    Noise generated in Bayer space -> demosaiced -> CCM-mixed ->
    injected in linear space before gamma-compression, so it inherits
    real CFA period-2 correlation + cross-channel covariance + shadow
    compression. PRNU is a fresh multiplicative smooth field (no donor
    residuals - triangle-test safe).
    """
    B, C, H, W = x0.shape
    gen = torch.Generator(device=device).manual_seed(seed)
    parts = {}
    # 1) CFA-correlated noise: white noise in Bayer space, demosaiced
    z_cfa = torch.randn(2, 4, H // 2, W // 2, device=device, generator=gen)
    cfa = _bilinear_demosaic(z_cfa, H, W)  # [2,3,H,W]
    parts['cfa'] = cfa
    # 2) cross-channel covariance: second demosaiced field pre-mixed by a
    #    random plausible CCM (detectors check instant cross-channel corr)
    z_ccm = torch.randn(1, 4, H // 2, W // 2, device=device, generator=gen)
    n = _bilinear_demosaic(z_ccm, H, W)
    ccm = torch.tensor([[1.6, -0.4, -0.2],
                        [-0.3, 1.5, -0.2],
                        [-0.2, -0.4, 1.7]], device=device)
    parts['ccm'] = torch.einsum('ij,bjhw->bihw', ccm, n)
    # 3) shot noise in linear space (heteroscedastic)
    parts['shot'] = None  # computed per-image in make_delta
    # 4) fresh PRNU-like multiplicative gain field: smooth random field
    #    (NOT donor-extracted -> triangle-test safe)
    k_lo = torch.randn(1, 1, H // 8, W // 8, device=device, generator=gen)
    K = F.interpolate(k_lo, size=(H, W), mode='bicubic', align_corners=False)
    K = K / K.std().clamp_min(1e-6) * 0.01  # ~1% gain std
    parts['prnu'] = K.expand(1, 3, H, W)
    # 5) row noise (survives JPEG: near-DC horizontally)
    parts['row'] = torch.randn(1, 3, H, 1, device=device, generator=gen).expand(1, 3, H, W) * 0.001
    # 6) low-freq smooth field (NR/vignetting residue, imperceptible)
    lo = torch.randn(2, 3, H // 16, W // 16, device=device, generator=gen)
    parts['low'] = F.interpolate(lo, size=(H, W), mode='bicubic', align_corners=False)
    return parts


def _linearize(x):
    """sRGB -> linear (gamma expand)."""
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).clamp_min(0).pow(2.4))


def _delinearize(x):
    """linear -> sRGB."""
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clamp_min(0).pow(1 / 2.4) - 0.055)


def phys_noise_attack(x, surrogates=None, a_real=None, a_fake=None,
                      clip_model=None, eps=12 / 255, max_steps=60,
                      alpha0=0.02, momentum=1.0, lam_anchor=5.0,
                      thresh=0.4, gamma=0.12, pix_channel=True, jpeg_qs=(),
                      device=DEV, verbose=False, seed=None):
    """Evasion via physically-correct camera-noise parameterization.

    delta = w_cfa @ CFA_noise + w_ccm @ CCM_noise + w_shot * shot(x)
            + w_prnu * x_lin * K + w_row * row + w_low @ low + m_px
    injected in linear space (heteroscedastic in sRGB = real physics),
    then gamma-compressed. Optional free pixel channel for steering.
    """
    import math
    from universal import anchor_loss, get_clip, build_anchors
    x = x.to(device)
    x0 = x.clone()
    B = x0.shape[0]
    if surrogates:
        for s in surrogates:
            for p in s.parameters():
                p.requires_grad_(False)
    if clip_model is None:
        clip_model = get_clip(device)
    if a_real is None or a_fake is None:
        a_real, a_fake = build_anchors(device)
    parts = _physics_noise_basis(x0, device=device, seed=0 if seed is None else seed)
    x_lin = _linearize(x0.clamp(1e-4, 1 - 1e-4))
    shot_dir = torch.sqrt(x_lin.clamp_min(1e-4)) * torch.randn(
        x0.shape, device=device,
        generator=torch.Generator(device=device).manual_seed(7 if seed is None else 1000 + seed))

    wv = {
        'w_cfa': torch.zeros(B, parts['cfa'].shape[0], device=device),
        'w_ccm': torch.zeros(B, device=device),
        'w_shot': torch.zeros(B, device=device),
        'w_prnu': torch.zeros(B, device=device),
        'w_row': torch.zeros(B, device=device),
        'w_low': torch.zeros(B, parts['low'].shape[0], device=device),
    }
    if pix_channel:
        wv['m_px'] = torch.zeros(B, 3, x0.shape[2], x0.shape[3], device=device)
    g_w = {k: torch.zeros_like(v) for k, v in wv.items()}

    def make_delta(w):
        d = torch.einsum('bk,kchw->bchw', w['w_cfa'], parts['cfa'])
        d = d + parts['ccm'] * w['w_ccm'].view(-1, 1, 1, 1)
        d = d + shot_dir * w['w_shot'].view(-1, 1, 1, 1)
        # multiplicative PRNU in linear space
        d = d + (x_lin * parts['prnu']) * w['w_prnu'].view(-1, 1, 1, 1)
        d = d + parts['row'] * w['w_row'].view(-1, 1, 1, 1)
        d = d + torch.einsum('bk,kchw->bchw', w['w_low'], parts['low'])
        # linear-space delta -> convert back to sRGB approximately
        if 'm_px' in w:
            d = d + w['m_px']
        return d

    def project_gd(gd, grad_acc):
        grad_acc['w_cfa'] += torch.einsum('bchw,kchw->bk', gd, parts['cfa'])
        grad_acc['w_ccm'] += (gd * parts['ccm']).flatten(1).sum(1)
        grad_acc['w_shot'] += (gd * shot_dir).flatten(1).sum(1)
        grad_acc['w_prnu'] += (gd * x_lin * parts['prnu']).flatten(1).sum(1)
        grad_acc['w_row'] += (gd * parts['row']).flatten(1).sum(1)
        grad_acc['w_low'] += torch.einsum('bchw,kchw->bk', gd, parts['low'])
        if 'm_px' in grad_acc:
            grad_acc['m_px'] += gd

    eps_t = eps
    best_adv, best_norm = None, float('inf')
    for i in range(max_steps):
        adv = (x0 + make_delta(wv)).clamp(0, 1)
        with torch.no_grad():
            worst = max(s.prob_fake(adv).max().item() for s in surrogates) if surrogates else 1.0
            for q in jpeg_qs:
                aj = diff_jpeg(adv, q)
                worst = max(worst, max(s.prob_fake(aj).max().item() for s in surrogates))
            fooled = worst < thresh
            norm = float((adv - x0).abs().max())
        if fooled and norm < best_norm:
            best_norm = norm
            best_adv = adv.clone()
        eps_t *= (1 - gamma) if fooled else (1 + gamma)
        eps_t = max(1 / 255, min(eps_t, eps))

        grad_acc = {k: torch.zeros_like(v) for k, v in wv.items()}
        for s in surrogates or []:
            d = make_delta(wv).requires_grad_(True)
            pf = s.prob_fake((x0 + d).clamp(0, 1))
            l = -torch.log(1 - pf.clamp(max=1 - 1e-6)).mean()
            project_gd(torch.autograd.grad(l, d)[0].detach(), grad_acc)
            for q in jpeg_qs:
                d = make_delta(wv).requires_grad_(True)
                pf_j = s.prob_fake(diff_jpeg((x0 + d).clamp(0, 1), q))
                l_j = -torch.log(1 - pf_j.clamp(max=1 - 1e-6)).mean()
                project_gd(torch.autograd.grad(l_j, d)[0].detach(), grad_acc)
        if a_real is not None:
            d = make_delta(wv).requires_grad_(True)
            la = lam_anchor * anchor_loss(clip_model, (x0 + d).clamp(0, 1), a_real, a_fake)
            project_gd(torch.autograd.grad(la, d)[0].detach(), grad_acc)

        a_t = alpha0 * 0.5 * (1 + math.cos(i / max_steps * math.pi))
        for k, v in wv.items():
            ga = grad_acc[k].reshape(grad_acc[k].shape[0], -1)
            gn = (ga / ga.abs().sum(1, keepdim=True).clamp_min(1e-12)).reshape(grad_acc[k].shape)
            g_w[k] = momentum * g_w[k] + gn
            wv[k] = (v - a_t * g_w[k].sign()).detach()
        # bound delta
        d = make_delta(wv)
        n = d.flatten(1).abs().max(1).values.clamp_min(1e-8)
        scale = (eps_t / n).clamp(max=1.0)
        for k in wv:
            wv[k] = wv[k] * scale.reshape(-1, *([1] * (wv[k].ndim - 1)))
        torch.cuda.empty_cache()
        if verbose:
            print(f'  step {i} eps_t={eps_t:.4f} worst={worst:.3f}', flush=True)

    out = best_adv if best_adv is not None else (x0 + make_delta(wv)).clamp(0, 1)
    phys_noise_attack.last_norms = getattr(phys_noise_attack, 'last_norms', [])
    phys_noise_attack.last_norms.append(
        best_norm if best_adv is not None else float((out - x0).abs().max()))
    return out.detach()
