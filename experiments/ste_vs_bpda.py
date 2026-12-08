"""JPEG-aware attack bake-off: identity-BPDA (as published) vs true STE chain.
Arms at matched budget; evaluate through REAL PIL JPEG at several qualities."""
import sys, time, json, io
import numpy as np
import torch
from pathlib import Path
from PIL import Image

import os
ROOT = Path(os.environ.get('EVASION_ROOT', Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ROOT))
DEV = 'cuda'
N = 12
JPEG_QS = [85, 75]
EVAL_QS = [100, 95, 85, 75, 50]

def load_images(files, size=256):
    return torch.stack([torch.from_numpy(
        np.asarray(Image.open(f).convert('RGB').resize((size, size), Image.BICUBIC),
                   dtype='float32') / 255.).permute(2, 0, 1) for f in files])

import poc.detectors as D
from poc.universal import build_anchors, get_clip
from poc.stealth import minnorm_attack, diff_jpeg
from poc.universal import anchor_loss
import torch.nn.functional as F
import math

files = sorted((ROOT / 'data/ai').glob('*.png'))[80:80 + N]
x = load_images(files).to(DEV)
names = [f.stem for f in files]

from poc.hf_detectors import HFDet
dets = D.load_detectors(['indist', 'indistadv', 'npr', 'hfvit'], DEV)
DETNAMES = ['indist', 'indistadv', 'npr', 'hfvit']
for hn, repo in [('smogy_swin', 'Smogy/SMOGY-Ai-images-detector'),
                 ('ateeqq_siglip', 'Ateeqq/ai-vs-human-image-detector'),
                 ('nyuad_3cls', 'NYUAD-ComNets/NYUAD_AI-generated_images_detector'),
                 ('hemgg', 'Hemgg/AI-vs-Real-Image-Detection')]:
    dets.append(HFDet(repo, device=DEV, name=hn))
    DETNAMES.append(hn)
clip_model = get_clip(DEV)
a_real, a_fake = build_anchors(DEV)

def jpeg_pil(t, q):
    """Real PIL JPEG on a [1,3,H,W] float tensor -> float tensor."""
    outs = []
    for im in t:
        arr = (im.permute(1, 2, 0).cpu().numpy() * 255).round().astype('uint8')
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, 'JPEG', quality=q)
        buf.seek(0)
        a = np.asarray(Image.open(buf).convert('RGB'), dtype='float32') / 255.
        outs.append(torch.from_numpy(a).permute(2, 0, 1))
    return torch.stack(outs).to(t.device)

def minnorm_ste(x0, surrogates, a_real, a_fake, clip_model,
                eps=12/255., max_steps=40, thresh=0.4, gamma=0.12,
                alpha0=2/255., momentum=1.0, jpeg_qs=()):
    """minnorm_attack variant: jpeg views chain gradients THROUGH diff_jpeg."""
    x0 = x0.detach().clone()
    delta = torch.zeros_like(x0)
    g = torch.zeros_like(x0)
    eps_t = eps
    best, best_n = None, 1e9
    for i in range(max_steps):
        adv = (x0 + delta).clamp(0, 1)
        fooled_all = True
        for s in surrogates:
            pf = s.prob_fake(adv.detach())
            if pf.max().item() >= thresh:
                fooled_all = False
        if fooled_all:
            n = delta.flatten(1).abs().max(1).values.max().item()
            if best is None or n < best_n:
                best, best_n = adv.detach().clone(), n
            eps_t *= (1 - gamma)
        else:
            eps_t *= (1 + gamma)
        eps_t = max(1/255, min(eps_t, eps))
        grad = torch.zeros_like(x0)
        terms = []
        advr = adv.detach().requires_grad_(True)
        for s in surrogates:
            # clean view
            pf = s.prob_fake(advr)
            l = -torch.log(1 - pf.clamp(max=1 - 1e-6)).mean()
            terms.append(torch.autograd.grad(l, advr)[0].detach())
            # jpeg views: chain through diff_jpeg STE w.r.t. advr
            for q in jpeg_qs:
                v = diff_jpeg(advr, q)
                pf = s.prob_fake(v)
                l = -torch.log(1 - pf.clamp(max=1 - 1e-6)).mean()
                terms.append(torch.autograd.grad(l, advr)[0].detach())
        advr.requires_grad_(False)
        if a_real is not None:
            advr2 = adv.detach().requires_grad_(True)
            la = anchor_loss(clip_model, advr2, a_real, a_fake)
            terms.append(5.0 * torch.autograd.grad(la, advr2)[0].detach())
        for t in terms:
            flat = t.flatten(1)
            denom = flat.abs().sum(1, keepdim=True).clamp_min(1e-12)
            grad += (flat / denom).view_as(t)
        grad = F.normalize(grad.flatten(1), p=1, dim=1).reshape(grad.shape)
        a_t = alpha0 * 0.5 * (1 + math.cos(i / max_steps * math.pi))
        g = momentum * g + grad
        delta = (delta - a_t * g.sign()).clamp(-eps_t, eps_t).detach()
    if best is None:
        return (x0 + delta).clamp(0, 1).detach()
    return best

out = {}
for arm, fn in [('bpda', None), ('ste', minnorm_ste)]:
    advs = []
    t0 = time.time()
    for i in range(N):
        if fn is None:
            a = minnorm_attack(x[i:i+1], surrogates=dets, a_real=a_real, a_fake=a_fake,
                               clip_model=clip_model, eps=12/255., max_steps=40,
                               thresh=0.4, gamma=0.12, jpeg_qs=JPEG_QS)
        else:
            a = fn(x[i:i+1], surrogates=dets, a_real=a_real, a_fake=a_fake,
                   clip_model=clip_model, eps=12/255., max_steps=40,
                   thresh=0.4, gamma=0.12, jpeg_qs=JPEG_QS)
        advs.append(a)
        if i % 5 == 0:
            print(f'{arm} crafted {i}/{N} t={time.time()-t0:.0f}s', flush=True)
    adv = torch.cat(advs)
    torch.save(adv.cpu(), ROOT / f'results/ste_{arm}_adv.pt')
    linf = (adv - x).flatten(1).abs().max(1).values
    out[arm] = {'linf_med': float(linf.median()), 'eval': {}}
    for q in EVAL_QS:
        tj = adv if q == 100 else jpeg_pil(adv, q)
        evs = {}
        joint = torch.ones(len(tj))
        for name, s in zip(DETNAMES, dets):
            pf = s.prob_fake(tj).cpu()
            evs[name] = float((pf < 0.5).float().mean())
            joint = joint * (pf < 0.5).float()
        out[arm]['eval'][f'q{q}'] = evs
        out[arm]['eval'][f'q{q}_joint'] = float(joint.mean())
        print(f'{arm} q{q}: joint {out[arm]["eval"][f"q{q}_joint"]:.2f}', flush=True)
    json.dump(out, open(ROOT / 'results/ste_vs_bpda.json', 'w'), indent=1)
print('saved', flush=True)
