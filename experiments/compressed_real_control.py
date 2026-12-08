"""Compressed-real control: does compression push REAL photos fake-ward on NPR?
If yes: quantization destroys correlation evidence (NPR loses the real class too).
If no: attacked-fake failure under compression is OOD blocking artifacts, not erasure."""
import sys, io, json
import numpy as np
import torch
from pathlib import Path
from PIL import Image

import os
ROOT = Path(os.environ.get('EVASION_ROOT', Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ROOT))
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
SIZE = 256

def load(files):
    return torch.stack([torch.from_numpy(
        np.asarray(Image.open(f).convert('RGB').resize((SIZE, SIZE), Image.BICUBIC),
                   dtype='float32') / 255.).permute(2, 0, 1) for f in files])

def jpeg_round(t, q):
    outs = []
    for im in t:
        arr = (im.permute(1, 2, 0).cpu().numpy() * 255).round().astype('uint8')
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, 'JPEG', quality=q)
        buf.seek(0)
        a = np.asarray(Image.open(buf).convert('RGB'), dtype='float32') / 255.
        outs.append(torch.from_numpy(a).permute(2, 0, 1))
    return torch.stack(outs)

import detectors as D
import sys as _s
_s.path.insert(0, str(ROOT / 'poc'))
import poc.detectors as D2

fakes = load(sorted((ROOT / 'data/ai').glob('*.png'))[80:120])
reals = load(sorted((ROOT / 'data/real').glob('*.jpg'))[80:120])

d = D2.load_detectors(['npr'], DEV)[0]
out = {}
for q in [100, 95, 85, 75]:
    fq = fakes if q == 100 else jpeg_round(fakes, q)
    rq = reals if q == 100 else jpeg_round(reals, q)
    pf = d.score_batch(fq.to(DEV)).cpu().numpy()
    pr = d.score_batch(rq.to(DEV)).cpu().numpy()
    out[f'q{q}'] = {'fake_pf_mean': float(pf.mean()), 'real_pf_mean': float(pr.mean()),
                    'fake_ev': float((pf < 0.5).mean()), 'real_fp': float((pr > 0.5).mean())}
    print(f"q{q}: fakes pf {pf.mean():.3f} (ev {(pf<0.5).mean():.2f}) | reals pf {pr.mean():.3f} (fp {(pr>0.5).mean():.2f})", flush=True)
json.dump(out, open(ROOT / 'results/compressed_real_control.json', 'w'), indent=1)
print('saved', flush=True)
