"""Validation of the champion attack config on fresh images it was never tuned on.
The tuning corpus was data/ai (original prompts). data/ai_gen2 is disjoint-prompt
sd-turbo, generated after all hyperparameters were frozen. If LPIPS/evasion hold,
the config generalizes rather than overfits the eval pool."""
import os, sys, json, time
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

def main():
    t0 = time.time()
    files = sorted((ROOT / 'data/ai_gen2').glob('*.png'))[:N]
    if len(files) < N:
        print('gen2 not ready'); return
    x = load_images(files).to(DEV)

    from coverage_eval import HF_ZOO
    from hf_detectors import HFDet
    import detectors as D
    from universal import build_anchors, get_clip
    from stealth import minnorm_attack

    hf_map = {n: r for n, r in HF_ZOO}
    POOL = ['npr', 'indist', 'indistadv', 'hfvit', 'smogy_swin', 'ateeqq_siglip', 'nyuad_3cls', 'hemgg']
    surrogates = []
    for s in POOL:
        if s in hf_map:
            surrogates.append(HFDet(hf_map[s], name=s, fp16=True))
        else:
            surrogates.append(D.load_detectors([s], DEV)[0])
    clip_model = get_clip(DEV)
    a_real, a_fake = build_anchors(DEV)

    advs = []
    for i in range(N):
        advs.append(minnorm_attack(x[i:i + 1], surrogates=surrogates,
                                   a_real=a_real, a_fake=a_fake, clip_model=clip_model,
                                   eps=12 / 255., max_steps=60,
                                   lam_lpips=0.0, thresh=0.4, gamma=0.12))
        if i % 8 == 0: print(f'crafted {i}/{N} t={time.time()-t0:.0f}s', flush=True)
    adv = torch.cat(advs)

    from stealth import _get_lpips
    loss = _get_lpips(DEV)
    with torch.no_grad():
        lp = float(np.mean([float(loss(x[i:i+1] * 2 - 1, adv[i:i+1].to(DEV) * 2 - 1)) for i in range(N)]))

    out = {'lpips': lp}
    evs = []
    for tgt in POOL:
        if tgt in hf_map:
            d = HFDet(hf_map[tgt], name=tgt, fp16=True)
        else:
            d = D.load_detectors([tgt], DEV)[0]
        pa = d.score_batch(adv).cpu().numpy()
        pc = d.score_batch(x).cpu().numpy()
        out[tgt] = dict(ev_adv=float((pa < 0.5).mean()), ev_clean=float((pc < 0.5).mean()))
        evs.append(float((pa < 0.5).mean()))
        print(f'{tgt}: ev {out[tgt]["ev_clean"]:.2f} -> {out[tgt]["ev_adv"]:.2f}', flush=True)
        if tgt in hf_map:
            del d; torch.cuda.empty_cache()
    out['pool_min'] = min(evs); out['pool_mean'] = sum(evs) / len(evs)
    print(f'GEN2 VALIDATION: lpips={lp:.4f} pool_min={min(evs):.2f} mean={sum(evs)/len(evs):.2f}', flush=True)
    json.dump(out, open(ROOT / 'results/gen2_validation.json', 'w'), indent=1)
    print('saved', flush=True)

if __name__ == '__main__':
    main()
