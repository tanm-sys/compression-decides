"""CLIP-anchor ablation standalone: memory-careful."""
import sys, json, time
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

x = load_images(sorted((ROOT / 'data/ai').glob('*.png'))[80:80 + N]).to(DEV)
clip_model = get_clip(DEV)
a_real, a_fake = build_anchors(DEV)
surrs = [D.load_detectors(['npr'], DEV)[0]]
out = {}
for tag, lam in [('with_anchor', 5.0), ('no_anchor', 0.0)]:
    advs = []
    t0 = time.time()
    for i in range(N):
        advs.append(minnorm_attack(x[i:i + 1], surrogates=surrs,
                                   a_real=a_real, a_fake=a_fake, clip_model=clip_model,
                                   eps=12 / 255., max_steps=60, thresh=0.4, gamma=0.12,
                                   lam_anchor=lam))
        torch.cuda.empty_cache()
        if i % 10 == 0: print(f'{tag} {i}/{N} t={time.time()-t0:.0f}s', flush=True)
    adv = torch.cat(advs)
    evs = {}
    for tgt in ['npr', 'indist', 'univfd']:
        try:
            d = D.load_detectors([tgt], DEV)[0]
            pa = d.score_batch(adv).cpu().numpy()
            pc = d.score_batch(x).cpu().numpy()
            evs[tgt] = dict(ev_adv=float((pa < 0.5).mean()), ev_clean=float((pc < 0.5).mean()))
            print(f'{tag} -> {tgt}: {evs[tgt]}', flush=True)
            del d
        except Exception as e:
            print(f'{tgt} err {e}', flush=True)
        torch.cuda.empty_cache()
    out[f'clip_ablation_{tag}'] = evs
    json.dump(out, open(ROOT / 'results/clip_ablation.json', 'w'), indent=1)
    print('saved', flush=True)
print('DONE', flush=True)
