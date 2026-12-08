"""Corrected transfer experiment: craft AND score through the canonical detector
preprocessing (bicubic-resize no-op at 256px + center-crop 224, normalized).
The gradient only flows to the central crop - the realistic deployment surface.
Conditions: indist2 (same data), indist3a (disjoint prompts), indist3b (SD-1.5),
plus indist self-attack whitebox control. Continuous + PNG-quantized scoring."""
import sys, time, json, io
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image

import os
ROOT = Path(os.environ.get('EVASION_ROOT', Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ROOT / 'experiments'))
import os
DEV = os.environ.get('EVASION_DEVICE', 'cuda' if __import__('torch').cuda.is_available() else 'cpu')
N = 40
EPS = 8 / 255.
STEPS = 20
ALPHA = 2 / 255.

def load_ckpt(name):
    import torchvision.models as M
    m = M.resnet50(weights=None)
    m.fc = torch.nn.Linear(2048, 1)
    sd = torch.load(ROOT / 'bench' / f'{name}_resnet50.pth', map_location='cpu', weights_only=False)
    m.load_state_dict(sd)
    return m.to(DEV).eval()

def canon(x):
    """Canonical preprocessing: center-crop 224 from 256, normalize. Differentiable."""
    c = x[:, :, 16:240, 16:240]
    return (c - 0.5) / 0.5

def score_canon(m, x):
    with torch.no_grad():
        lg = m(canon(x.to(DEV))).flatten()
    return torch.sigmoid(lg).cpu().numpy()

def pgd_canon(m, x0, eps=EPS, steps=STEPS):
    x0g = x0.unsqueeze(0).to(DEV)
    delta = torch.zeros_like(x0g, requires_grad=True)
    for _ in range(steps):
        xin = torch.clamp(x0g + delta, 0, 1)
        lg = m(canon(xin)).flatten().sum()
        g = torch.autograd.grad(lg, delta)[0]
        with torch.no_grad():
            delta -= ALPHA * torch.sign(g)
            delta.clamp_(-eps, eps)
            delta.data = torch.clamp(x0g + delta, 0, 1) - x0g
    return (x0g + delta).detach().clamp(0, 1)

def png_round(t):
    arr = (t.permute(1, 2, 0).cpu().numpy() * 255).round().astype('uint8')
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, 'PNG')
    buf.seek(0)
    a = np.asarray(Image.open(buf).convert('RGB'), dtype='float32') / 255.
    return torch.from_numpy(a).permute(2, 0, 1)

files = sorted((ROOT / 'data/ai').glob('*.png'))[80:80 + N]
x = torch.stack([torch.from_numpy(
    np.asarray(Image.open(f).convert('RGB').resize((256, 256), Image.BICUBIC), dtype='float32') / 255.
).permute(2, 0, 1) for f in files])

target = load_ckpt('indist')
out = {'n': N, 'clean_target': {'canonical': score_canon(target, x).tolist()}}
print('clean canon pf mean', float(np.mean(out['clean_target']['canonical'])), flush=True)

for cond in ['indist', 'indist2', 'indist3a', 'indist3b']:
    ckpt = 'indist' if cond == 'indist' else cond
    try:
        surr = load_ckpt(ckpt)
    except Exception as e:
        print(f'{cond}: load fail {e}', flush=True)
        continue
    advs = []
    t0 = time.time()
    for i in range(N):
        advs.append(pgd_canon(surr, x[i]))
    adv = torch.cat(advs)
    print(f'{cond} crafted in {time.time()-t0:.0f}s', flush=True)
    # continuous scoring through canonical target pipeline
    sc_cont = score_canon(target, adv)
    # png-quantized scoring
    advq = torch.stack([png_round(a) for a in adv])
    sc_png = score_canon(target, advq)
    out[cond] = {
        'ev_cont': float((sc_cont < 0.5).mean()),
        'ev_png': float((sc_png < 0.5).mean()),
        'pf_cont': sc_cont.tolist(),
        'pf_png': sc_png.tolist(),
        'linf_med': float((adv.cpu() - x).flatten(1).abs().max(1).values.median() * 255),
    }
    print(f'{cond} -> indist canonical: cont ev {out[cond]["ev_cont"]:.3f} png ev {out[cond]["ev_png"]:.3f}', flush=True)
    del surr; torch.cuda.empty_cache()
    json.dump(out, open(ROOT / 'results/transfer_canonical.json', 'w'), indent=1)
print('saved', flush=True)
