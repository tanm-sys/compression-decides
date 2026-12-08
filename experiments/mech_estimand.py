"""Corrected JPEG-survival estimand: measure J(x+d)-J(x) (delta through codec)
vs the contaminated J(x+d)-x. Uses shipped champion PNGs (bit-exact pipeline)."""
import sys, io, json
import numpy as np
from pathlib import Path
from PIL import Image

import os
ROOT = Path(os.environ.get('EVASION_ROOT', Path(__file__).resolve().parent.parent))
orig = sorted((ROOT / 'data/ai').glob('*.png'))[80:120]
advdir = ROOT / 'results/imperc_v1/adv'
SIZE = 256

def load(f):
    return np.asarray(Image.open(f).convert('RGB').resize((SIZE, SIZE), Image.BICUBIC),
                      dtype='float32') / 255.

def jpeg(arr, q):
    buf = io.BytesIO()
    Image.fromarray((arr * 255).round().astype('uint8')).save(buf, 'JPEG', quality=q)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert('RGB'), dtype='float32') / 255.

rows = []
advs = sorted(advdir.glob('*.png'))
for f, a in zip(orig, advs):
    if not a.exists():
        continue
    x = load(f); d_img = load(a)
    delta = d_img - x
    row = {'img': f.stem, 'delta_norm': float(np.linalg.norm(delta))}
    for q in [85, 95]:
        jx = jpeg(x, q); jd = jpeg(d_img, q)
        A = jd - jx            # correct: effect of delta through codec
        C = jd - x             # contaminated: includes codec noise on x
        for tag, v in [('A', A), ('C', C)]:
            num = float((v * delta).sum())
            row[f'{tag}_cos_q{q}'] = num / (np.linalg.norm(v) * np.linalg.norm(delta) + 1e-12)
            row[f'{tag}_projfrac_q{q}'] = num / (np.linalg.norm(delta) ** 2 + 1e-12)
            row[f'{tag}_normfrac_q{q}'] = np.linalg.norm(v) / (np.linalg.norm(delta) + 1e-12)
    rows.append(row)

keys = [k for k in rows[0] if k not in ('img', 'delta_norm')]
out = {k: float(np.mean([r[k] for r in rows])) for k in keys}
out['n'] = len(rows)
json.dump(out, open(ROOT / 'results/mech_estimand.json', 'w'), indent=1)
for k, v in out.items():
    print(f'{k}: {v:.3f}')
