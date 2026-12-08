"""Pure physics-basis factorial: pix_channel off/on, fresh per-image seeds.
What do the 8 physics coefficients achieve on their own? The honest Section 9."""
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
from stealth import phys_noise_attack

files = sorted((ROOT / 'data/ai').glob('*.png'))[80:80 + N]
x = load_images(files).to(DEV)
dets = D.load_detectors(['indist', 'indistadv', 'npr', 'hfvit'], DEV)
names = ['indist', 'indistadv', 'npr', 'hfvit']

out = {}
for arm, pix in [('pure_basis', False), ('with_pixel_channel', True)]:
    advs = []
    t0 = time.time()
    for i in range(N):
        a = phys_noise_attack(x[i:i+1], surrogates=dets, max_steps=60,
                              pix_channel=pix, seed=i)
        advs.append(a.cpu())
        if i % 10 == 0:
            print(f'{arm} {i}/{N} t={time.time()-t0:.0f}s', flush=True)
    adv = torch.cat(advs).to(DEV)
    out[arm] = {'linf_med': float((adv - x).flatten(1).abs().max(1).values.median() * 255)}
    for name, s in zip(names, dets):
        pa = s.prob_fake(adv).cpu().numpy()
        pc = s.prob_fake(x).cpu().numpy()
        out[arm][name] = dict(ev_adv=float((pa < 0.5).mean()), ev_clean=float((pc < 0.5).mean()))
        print(f'{arm} -> {name}: ev {out[arm][name]["ev_clean"]:.2f} -> {out[arm][name]["ev_adv"]:.2f}', flush=True)
    try:
        import lpips
        for net in ('alex', 'vgg'):
            l = lpips.LPIPS(net=net, verbose=False).to(DEV)
            vals = []
            for i in range(0, N, 8):
                with torch.no_grad():
                    vals += l((adv[i:i+8] * 2 - 1), (x[i:i+8] * 2 - 1)).flatten().cpu().tolist()
            out[arm][f'lpips_{net}'] = float(np.mean(vals))
            del l; torch.cuda.empty_cache()
    except Exception as e:
        print('lpips err', e, flush=True)
    json.dump(out, open(ROOT / 'results/physnoise_pure.json', 'w'), indent=1)
print('saved', flush=True)
