"""Leave-one-family-out experiment: remove all ResNet-family surrogates from the
attack pool, then measure evasion on the held-out ResNet detectors (indist, indist2,
indistadv). If family coverage is causal, held-out ResNets should survive far better.
Champion config: minnorm eps_cap=12/255, 60 steps, thresh=0.4, gamma=0.12.
"""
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
    files = sorted((ROOT / 'data/ai').glob('*.png'))[80:80 + N]
    x = load_images(files).to(DEV)

    from coverage_eval import HF_ZOO
    from hf_detectors import HFDet
    import detectors as D
    from universal import build_anchors, get_clip
    from stealth import minnorm_attack

    hf_map = {n: r for n, r in HF_ZOO}
    POOL = ['npr', 'hfvit', 'smogy_swin', 'ateeqq_siglip', 'nyuad_3cls', 'hemgg']  # NO ResNets
    surrogates = []
    for s in POOL:
        if s in hf_map:
            surrogates.append(HFDet(hf_map[s], name=s, fp16=True))
        else:
            surrogates.append(D.load_detectors([s], DEV)[0])
    clip_model = get_clip(DEV)
    a_real, a_fake = build_anchors(DEV)
    print(f'pool (no ResNets): {POOL}', flush=True)

    advs = []
    for i in range(N):
        advs.append(minnorm_attack(x[i:i + 1], surrogates=surrogates,
                                   a_real=a_real, a_fake=a_fake, clip_model=clip_model,
                                   eps=12 / 255., max_steps=60,
                                   lam_lpips=0.0, thresh=0.4, gamma=0.12))
        if i % 8 == 0: print(f'crafted {i}/{N} t={time.time()-t0:.0f}s', flush=True)
    adv = torch.cat(advs)

    out = {}
    # held-out ResNet family targets
    for tgt in ['indist', 'indist2', 'indistadv']:
        d = D.load_detectors([tgt], DEV)[0]
        pa = d.score_batch(adv).cpu().numpy()
        pc = d.score_batch(x).cpu().numpy()
        out[tgt] = dict(ev_adv=float((pa < 0.5).mean()), ev_clean=float((pc < 0.5).mean()),
                        pf_adv=float(pa.mean()), pf_clean=float(pc.mean()))
        print(f'LOFO target {tgt}: ev {out[tgt]["ev_clean"]:.2f} -> {out[tgt]["ev_adv"]:.2f} (pf {pc.mean():.2f}->{pa.mean():.2f})', flush=True)
        del d
        torch.cuda.empty_cache()
    # also sanity: in-pool still broken?
    for tgt in ['npr', 'hfvit']:
        d = D.load_detectors([tgt], DEV)[0]
        pa = d.score_batch(adv).cpu().numpy()
        out[tgt] = dict(ev_adv=float((pa < 0.5).mean()))
        print(f'in-pool {tgt}: ev {pa.mean():.2f}->{(pa<0.5).mean():.2f}', flush=True)
        del d
        torch.cuda.empty_cache()

    json.dump(out, open(ROOT / 'results/lofo_resnet.json', 'w'), indent=1)
    print('saved results/lofo_resnet.json', flush=True)

if __name__ == '__main__':
    main()
