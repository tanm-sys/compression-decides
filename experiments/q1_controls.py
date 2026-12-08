"""Q1-review control experiments, chained:
1. random-noise control (same-norm random perturbations - does ANY noise evade?)
2. transfer re-run with per-image logging for paired stats
3. CLIP-anchor ablation (with vs without anchor term)
Writes results/q1_controls.json progressively.
"""
import sys, json, io, time
import numpy as np
import torch
from pathlib import Path
from PIL import Image

import os
ROOT = Path(os.environ.get('EVASION_ROOT', Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ROOT / 'experiments'))
import os
DEV = os.environ.get('EVASION_DEVICE', 'cuda' if __import__('torch').cuda.is_available() else 'cpu')
N = 40
OUT = {}

def load_images(files, size=256):
    return torch.stack([torch.from_numpy(
        np.asarray(Image.open(f).convert('RGB').resize((size, size), Image.BICUBIC),
                   dtype='float32') / 255.).permute(2, 0, 1) for f in files])

def log(tag, obj):
    OUT[tag] = obj
    json.dump(OUT, open(ROOT / 'results/q1_controls.json', 'w'), indent=1)
    print('saved', tag, flush=True)

files = sorted((ROOT / 'data/ai').glob('*.png'))[80:80 + N]
x = load_images(files).to(DEV)

import detectors as D

# ---------- 1. random-noise control ----------
print('=== random noise control ===', flush=True)
rng = torch.Generator(device=DEV).manual_seed(123)
res = {}
for eps in [3 / 255., 12 / 255.]:
    noise = (torch.rand(x.shape, device=DEV, generator=rng) * 2 - 1) * eps
    xn = (x + noise).clamp(0, 1)
    row = {}
    for tgt in ['npr', 'indist', 'indistadv', 'hfvit']:
        d = D.load_detectors([tgt], DEV)[0]
        pa = d.score_batch(xn).cpu().numpy()
        pc = d.score_batch(x).cpu().numpy()
        row[tgt] = dict(ev_noise=float((pa < 0.5).mean()), ev_clean=float((pc < 0.5).mean()),
                        pf_noise=float(pa.mean()), per_image=[int(v) for v in (pa < 0.5)])
        del d; torch.cuda.empty_cache()
    res[f'eps{int(eps * 255)}'] = row
    print(f'random noise eps{int(eps*255)}: ' + str({t: round(r["ev_noise"], 2) for t, r in row.items()}), flush=True)
log('random_noise', res)

# ---------- 2. transfer per-image rerun (paired stats) ----------
print('=== transfer per-image rerun ===', flush=True)
import torch.nn as nn
import torchvision.models as M

def build_resnet(ckpt):
    m = M.resnet50(); m.fc = nn.Linear(2048, 1)
    m.load_state_dict(torch.load(ROOT / 'bench' / ckpt, map_location='cpu'))
    m.to(DEV).eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m

def norm(x): return (x - 0.5) / 0.5

def pgd_craft(m, x0, eps=8 / 255., steps=20, alpha=2 / 255.):
    x0g = x0.unsqueeze(0).to(DEV)
    delta = torch.zeros_like(x0g, requires_grad=True)
    for _ in range(steps):
        xin = torch.clamp(x0g + delta, 0, 1)
        x224 = torch.nn.functional.interpolate(xin, size=(224, 224), mode='bilinear', align_corners=False)
        lg = m(norm(x224)).flatten().sum()
        g = torch.autograd.grad(lg, delta)[0]
        with torch.no_grad():
            delta -= alpha * torch.sign(g)
            delta.clamp_(-eps, eps)
            delta.data = torch.clamp(x0g + delta, 0, 1) - x0g
    return (x0g + delta).detach().clamp(0, 1)

indist = build_resnet('indist_resnet50.pth')
surrs = {t: build_resnet(c) for t, c in [('indist2', 'indist2_resnet50.pth'),
                                          ('indist3a', 'indist3a_resnet50.pth'),
                                          ('indist3b', 'indist3b_resnet50.pth')]}
per_image = {}
for tag, sm in surrs.items():
    evs = []
    for i in range(N):
        adv_i = pgd_craft(sm, x[i].cpu()).squeeze(0)
        x224 = torch.nn.functional.interpolate(adv_i.unsqueeze(0).to(DEV), size=(224, 224), mode='bilinear', align_corners=False)
        with torch.no_grad():
            pf = float(torch.sigmoid(indist(norm(x224)).flatten()[0]))
        evs.append(int(pf < 0.5))
        if i % 10 == 0: print(f'{tag} {i}/{N}', flush=True)
    per_image[tag] = evs
    print(f'{tag}: {sum(evs)}/{N} evade', flush=True)
# paired discordant counts
pairs = {}
keys = list(per_image)
for i in range(len(keys)):
    for j in range(i + 1, len(keys)):
        a, b = per_image[keys[i]], per_image[keys[j]]
        n10 = sum(1 for p, q in zip(a, b) if p == 1 and q == 0)
        n01 = sum(1 for p, q in zip(a, b) if p == 0 and q == 1)
        # McNemar exact binomial
        from math import comb
        n = n10 + n01
        k = min(n10, n01)
        pval = sum(comb(n, t) for t in range(0, k + 1)) * 2 / (2 ** n) if n else 1.0
        pairs[f'{keys[i]}_vs_{keys[j]}'] = dict(n10=n10, n01=n01, mcnemar_p=round(min(pval, 1.0), 4))
        print(f'mcnemar {keys[i]} vs {keys[j]}: n10={n10} n01={n01} p={pval:.4f}', flush=True)
log('transfer_paired', dict(per_image=per_image, pairs=pairs))

# ---------- 3. CLIP-anchor ablation ----------
print('=== CLIP-anchor ablation ===', flush=True)
from universal import build_anchors, get_clip
from stealth import minnorm_attack
clip_model = get_clip(DEV)
a_real, a_fake = build_anchors(DEV)
surrs2 = [D.load_detectors(['npr'], DEV)[0]]
for tag, use_anchor in [('with_anchor', True), ('no_anchor', False)]:
    ar, af = (a_real, a_fake) if use_anchor else (None, None)
    # minnorm needs anchors: pass zero lambda if None not supported - use lam=0 effect by anchors=None
    evs = {}
    advs = []
    for i in range(N):
        advs.append(minnorm_attack(x[i:i + 1], surrogates=surrs2,
                                   a_real=ar, a_fake=af, clip_model=clip_model,
                                   eps=12 / 255., max_steps=60, thresh=0.4, gamma=0.12,
                                   lam_anchor=5.0 if use_anchor else 0.0))
        if i % 10 == 0: print(f'{tag} {i}/{N}', flush=True)
    adv = torch.cat(advs)
    for tgt in ['npr', 'indist']:
        d = D.load_detectors([tgt], DEV)[0]
        pa = d.score_batch(adv).cpu().numpy()
        evs[tgt] = float((pa < 0.5).mean())
        del d; torch.cuda.empty_cache()
    print(f'{tag}: {evs}', flush=True)
    log(f'clip_ablation_{tag}', evs)

print('ALL_CONTROLS_DONE', flush=True)
