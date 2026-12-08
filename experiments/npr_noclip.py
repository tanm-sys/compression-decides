"""NPR-only control WITHOUT the CLIP anchor term, plus CLIP-only arm.
Decides whether the backbone-control conclusion was contaminated by the anchor."""
import sys, time, json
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

def load_images(files, size=256):
    return torch.stack([torch.from_numpy(
        np.asarray(Image.open(f).convert('RGB').resize((size, size), Image.BICUBIC),
                   dtype='float32') / 255.).permute(2, 0, 1) for f in files])

import detectors as D
from universal import build_anchors, get_clip
from stealth import minnorm_attack

files = sorted((ROOT / 'data/ai').glob('*.png'))[80:80 + N]
x = load_images(files).to(DEV)

npr_det = D.load_detectors(['npr'], DEV)[0]
clip_model = get_clip(DEV)
a_real, a_fake = build_anchors(DEV)

out = {}
for arm, surr, ar, af, cm in [
    ('npr_only', [npr_det], None, None, None),
]:
    advs = []
    t0 = time.time()
    for i in range(N):
        advs.append(minnorm_attack(x[i:i+1], surrogates=surr, a_real=ar, a_fake=af,
                                   clip_model=cm, eps=12/255., max_steps=60,
                                   thresh=0.4, gamma=0.12))
        if i % 10 == 0: print(f'{arm} crafted {i}/{N} t={time.time()-t0:.0f}s', flush=True)
    adv = torch.cat(advs)
    out[arm] = {'linf_med': float((adv-x).flatten(1).abs().max(1).values.median())}
    for tgt in ['npr', 'indist', 'indist2', 'indistadv']:
        d = D.load_detectors([tgt], DEV)[0]
        pa = d.score_batch(adv).cpu().numpy()
        pc = d.score_batch(x).cpu().numpy()
        out[arm][tgt] = dict(ev_adv=float((pa < 0.5).mean()), ev_clean=float((pc < 0.5).mean()),
                             pf_adv=float(pa.mean()), pf_clean=float(pc.mean()))
        print(f'{arm} -> {tgt}: ev {out[arm][tgt]["ev_clean"]:.2f} -> {out[arm][tgt]["ev_adv"]:.2f}', flush=True)
        del d; torch.cuda.empty_cache()
    json.dump(out, open(ROOT / 'results/npr_noclip_transfer.json', 'w'), indent=1)

# anchor-only arm: fixed-eps PGD on CLIP loss alone (min-norm controller is
# degenerate without a surrogate constraint, so use plain PGD instead)
from universal import anchor_loss
EPS = 8 / 255.
advs = []
for i in range(N):
    xi = x[i:i+1].clone()
    d = torch.zeros_like(xi)
    for it in range(60):
        advr = (xi + d).clamp(0, 1).detach().requires_grad_(True)
        la = anchor_loss(clip_model, advr, a_real, a_fake)
        g = torch.autograd.grad(la, advr)[0]
        d = (d - (2/255.) * g.sign()).clamp(-EPS, EPS)
    advs.append((xi + d).clamp(0, 1).detach())
    if i % 10 == 0: print(f'clip_only {i}/{N}', flush=True)
adv = torch.cat(advs)
arm = 'clip_only'
out[arm] = {'linf_med': float((adv-x).flatten(1).abs().max(1).values.median())}
for tgt in ['npr', 'indist', 'indist2', 'indistadv']:
    d = D.load_detectors([tgt], DEV)[0]
    pa = d.score_batch(adv).cpu().numpy()
    pc = d.score_batch(x).cpu().numpy()
    out[arm][tgt] = dict(ev_adv=float((pa < 0.5).mean()), ev_clean=float((pc < 0.5).mean()),
                         pf_adv=float(pa.mean()), pf_clean=float(pc.mean()))
    print(f'{arm} -> {tgt}: ev {out[arm][tgt]["ev_clean"]:.2f} -> {out[arm][tgt]["ev_adv"]:.2f}', flush=True)
    del d; torch.cuda.empty_cache()
json.dump(out, open(ROOT / 'results/npr_noclip_transfer.json', 'w'), indent=1)
print('saved', flush=True)
