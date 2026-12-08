"""Disjoint-data surrogate transfer test.
Craft PGD eps8 20-step attacks on three same-architecture surrogates that differ
in training data, and measure transfer to indist (the target):
  indist2  = same data, different seed (the original confounded surrogate)
  indist3a = disjoint sd-turbo prompts (same generator, different data)
  indist3b = SD-1.5 fakes (different generator entirely)
This isolates what 'architecture family knowledge' is actually worth.
"""
import sys, json
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as M
import torchvision.transforms as T
from pathlib import Path
from PIL import Image

import os
ROOT = Path(os.environ.get('EVASION_ROOT', Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ROOT / 'experiments'))
import os
DEV = os.environ.get('EVASION_DEVICE', 'cuda' if __import__('torch').cuda.is_available() else 'cpu')
EPS = 8 / 255.
STEPS = 20
ALPHA = 2 / 255.
N = 40

def build_resnet(ckpt):
    m = M.resnet50()
    m.fc = nn.Linear(2048, 1)
    m.load_state_dict(torch.load(ROOT / 'bench' / ckpt, map_location='cpu'))
    m.to(DEV).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m

def tf_img(f, size=256):
    im = Image.open(f).convert('RGB').resize((size, size), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1).float() / 255.
    return x

def norm(x):
    return (x - 0.5) / 0.5

def score(m, x):
    # x: (B,3,H,W) in 0..1 at 256px; resnet centercrop-style: resize to 224
    x224 = torch.nn.functional.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
    with torch.no_grad():
        lg = m(norm(x224).to(DEV)).flatten()
    return torch.sigmoid(lg).cpu().numpy()

def pgd_craft(m, x0, eps=EPS, steps=STEPS):
    # minimize sigmoid logit (drive toward 'real')
    x = x0.unsqueeze(0).to(DEV)
    x0g = x0.unsqueeze(0).to(DEV)
    delta = torch.zeros_like(x, requires_grad=True)
    for _ in range(steps):
        xin = torch.clamp(x0g + delta, 0, 1)
        x224 = torch.nn.functional.interpolate(xin, size=(224, 224), mode='bilinear', align_corners=False)
        lg = m(norm(x224)).flatten().sum()
        g = torch.autograd.grad(lg, delta)[0]
        with torch.no_grad():
            delta -= ALPHA * torch.sign(g)
            delta.clamp_(-eps, eps)
            delta.data = torch.clamp(x0g + delta, 0, 1) - x0g
    return (x0g + delta).detach().clamp(0, 1)

def lpips_pairs(a, b):
    sys.path.insert(0, str(ROOT / 'experiments'))
    from stealth import _get_lpips
    loss = _get_lpips(DEV)
    vals = []
    with torch.no_grad():
        for i in range(len(a)):
            vals.append(float(loss(a[i].unsqueeze(0).to(DEV) * 2 - 1, b[i].unsqueeze(0).to(DEV) * 2 - 1)))
    return float(np.mean(vals))

def main():
    indist = build_resnet('indist_resnet50.pth')
    surrs = {}
    for tag, ck in [('indist2', 'indist2_resnet50.pth'),
                    ('indist3a', 'indist3a_resnet50.pth'),
                    ('indist3b', 'indist3b_resnet50.pth')]:
        p = ROOT / 'bench' / ck
        if p.exists():
            surrs[tag] = build_resnet(ck)
        else:
            print(f'missing {ck}, skipping', flush=True)

    fake_files = sorted((ROOT / 'data/ai').glob('*.png'))[80:80 + N]
    real_files = sorted((ROOT / 'data/real').glob('*.jpg'))[80:80 + N]
    fakes = torch.stack([tf_img(f) for f in fake_files])
    reals = torch.stack([tf_img(f) for f in real_files])

    # baseline: clean evasion on indist
    pc = []
    for i in range(0, N, 8):
        pc.append(score(indist, fakes[i:i + 8]))
    pc = np.concatenate(pc)
    print(f'indist clean evasion: {(pc < 0.5).mean():.3f} (pf_mean {pc.mean():.3f})', flush=True)

    out = {}
    for tag, sm in surrs.items():
        advs = []
        for i in range(N):
            advs.append(pgd_craft(sm, fakes[i]).squeeze(0).cpu())
            if i % 10 == 0: print(f'{tag} crafted {i}/{N}', flush=True)
        pa = []
        for i in range(0, N, 8):
            pa.append(score(indist, torch.stack(advs[i:i + 8])))
        pa = np.concatenate(pa)
        ev = float((pa < 0.5).mean())
        lp = lpips_pairs(fakes, torch.stack(advs))
        out[tag] = dict(evasion=ev, pf_adv=float(pa.mean()), lpips=lp,
                        ci_n=N, ev_k=int((pa < 0.5).sum()))
        print(f'TRANSFER {tag}->indist: evasion={ev:.3f} pf={pa.mean():.3f} lpips={lp:.4f}', flush=True)

    json.dump(out, open(ROOT / 'results/disjoint_transfer.json', 'w'), indent=1)
    print('saved results/disjoint_transfer.json', flush=True)

if __name__ == '__main__':
    main()
