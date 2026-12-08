"""Three missing measurement artifacts, CPU-feasible:
1. Champion LPIPS on BOTH backbones (vgg + alex) - unify the perceptual-cost unit
2. DCT radial band energy distribution of champion perturbations (Section 7.4 artifact)
3. Mechanism null control: cosine alignment after q85 of RANDOM noise matched in norm
   to champion perturbations - is alignment collapse specific to adversarial direction?
"""
import sys, io, json
import numpy as np
from pathlib import Path
from PIL import Image

import os
ROOT = Path(os.environ.get('EVASION_ROOT', Path(__file__).resolve().parent.parent))
SIZE = 256
orig = sorted((ROOT / 'data/ai').glob('*.png'))[80:120]
advs = sorted((ROOT / 'results/imperc_v1/adv').glob('*.png'))

def load(f):
    return np.asarray(Image.open(f).convert('RGB').resize((SIZE, SIZE), Image.BICUBIC), dtype='float32') / 255.

def jpeg(arr, q):
    buf = io.BytesIO()
    Image.fromarray((arr * 255).round().astype('uint8')).save(buf, 'JPEG', quality=q)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert('RGB'), dtype='float32') / 255.

out = {}

# --- 1. LPIPS on both backbones (torch CPU) ---
try:
    import torch, lpips
    lv = lpips.LPIPS(net='vgg', verbose=False)
    la = lpips.LPIPS(net='alex', verbose=False)
    vv, aa = [], []
    for f, a in zip(orig, advs):
        x = torch.from_numpy(load(f)).permute(2, 0, 1)[None] * 2 - 1
        y = torch.from_numpy(load(a)).permute(2, 0, 1)[None] * 2 - 1
        with torch.no_grad():
            vv.append(float(lv(x, y)))
            aa.append(float(la(x, y)))
    out['lpips_champion'] = {'vgg_mean': float(np.mean(vv)), 'vgg_min': float(np.min(vv)),
                             'vgg_max': float(np.max(vv)), 'alex_mean': float(np.mean(aa)),
                             'alex_min': float(np.min(aa)), 'alex_max': float(np.max(aa))}
    print('lpips:', out['lpips_champion'], flush=True)
except Exception as e:
    out['lpips_champion'] = f'error: {e}'
    print('lpips err', e, flush=True)

# --- 2. DCT radial band energies ---
def dct2(a):
    # orthogonal 2D DCT via scipy if available, else fft magnitude approximation
    try:
        from scipy.fft import dctn
        return dctn(a, norm='ortho')
    except Exception:
        return np.fft.fft2(a)

bands = {(0.0, 0.1): 'low', (0.1, 0.3): 'mid', (0.3, 0.5): 'high'}
frac = {b: [] for b in bands.values()}
for f, a in zip(orig, advs):
    d = load(a) - load(f)
    g = d.mean(axis=2)  # luminance-ish
    F = dct2(g)
    h, w = F.shape
    fy = np.fft.fftfreq(h)[:, None] * 2  # cycles/pixel scaled to Nyquist=0.5
    fx = np.fft.fftfreq(w)[None, :] * 2
    r = np.sqrt((np.abs(fy) / 2) ** 2 + (np.abs(fx) / 2) ** 2)  # normalized 0..~0.5
    E = F ** 2
    tot = E.sum() + 1e-12
    for (lo, hi), name in bands.items():
        mask = (r >= lo) & (r < hi)
        frac[name].append(float(E[mask].sum() / tot))
out['dct_bands'] = {k: float(np.mean(v)) for k, v in frac.items()}
print('dct bands:', out['dct_bands'], flush=True)

# --- 3. mechanism null control ---
rng = np.random.default_rng(0)
cos_real, cos_null = [], []
for f, a in zip(orig, advs):
    x = load(f); advimg = load(a)
    delta = advimg - x
    # real: alignment of J(x+d)-J(x) with d
    A = jpeg(advimg, 85) - jpeg(x, 85)
    dn = np.linalg.norm(delta)
    cos_real.append(float((A * delta).sum() / (np.linalg.norm(A) * dn + 1e-12)))
    # null: random noise matched in norm, same pipeline
    for trial in range(3):
        noise = rng.standard_normal(delta.shape)
        noise *= dn / np.linalg.norm(noise)
        xn = np.clip(x + noise, 0, 1)
        noise = xn - x
        An = jpeg(xn, 85) - jpeg(x, 85)
        cos_null.append(float((An * noise).sum() / (np.linalg.norm(An) * np.linalg.norm(noise) + 1e-12)))
out['null_control'] = {'adv_cos_q85': float(np.mean(cos_real)),
                       'rand_cos_q85': float(np.mean(cos_null)),
                       'rand_cos_std': float(np.std(cos_null))}
print('null control:', out['null_control'], flush=True)

json.dump(out, open(ROOT / 'results/methodology_artifacts.json', 'w'), indent=1)
print('saved', flush=True)
