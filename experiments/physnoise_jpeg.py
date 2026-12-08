"""Measure JPEG survival of the camera-noise-basis attack - the missing cell.
Craft phys_noise_attack adversarials, score before and after JPEG q85/q75."""
import os, sys, json, io, time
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

def jpeg_round(x, q):
    out = []
    for i in range(len(x)):
        arr = (x[i].permute(1, 2, 0).cpu().numpy() * 255).round().astype('uint8')
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, 'JPEG', quality=q)
        buf.seek(0)
        rec = Image.open(buf).convert('RGB')
        out.append(torch.from_numpy(np.asarray(rec).copy()).permute(2, 0, 1).float() / 255.)
    return torch.stack(out)

def main():
    t0 = time.time()
    files = sorted((ROOT / 'data/ai').glob('*.png'))[80:80 + N]
    x = load_images(files).to(DEV)

    from coverage_eval import HF_ZOO
    from hf_detectors import HFDet
    import detectors as D
    from universal import build_anchors, get_clip
    from stealth import phys_noise_attack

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
        advs.append(phys_noise_attack(x[i:i + 1], surrogates=surrogates,
                                      a_real=a_real, a_fake=a_fake, clip_model=clip_model,
                                      eps=12 / 255., max_steps=60, thresh=0.4, gamma=0.12))
        if i % 8 == 0: print(f'crafted {i}/{N} t={time.time()-t0:.0f}s', flush=True)
    adv = torch.cat(advs)
    adv85 = jpeg_round(adv, 85)
    adv75 = jpeg_round(adv, 75)

    out = {}
    for tgt in POOL:
        if tgt in hf_map:
            d = HFDet(hf_map[tgt], name=tgt, fp16=True)
        else:
            d = D.load_detectors([tgt], DEV)[0]
        pa = d.score_batch(adv).cpu().numpy()
        pa85 = d.score_batch(adv85.to(DEV)).cpu().numpy()
        pa75 = d.score_batch(adv75.to(DEV)).cpu().numpy()
        pc = d.score_batch(x).cpu().numpy()
        out[tgt] = dict(ev_clean=float((pc < 0.5).mean()),
                        ev_adv=float((pa < 0.5).mean()),
                        ev_j85=float((pa85 < 0.5).mean()),
                        ev_j75=float((pa75 < 0.5).mean()))
        print(f'{tgt}: clean {out[tgt]["ev_clean"]:.2f} | adv {out[tgt]["ev_adv"]:.2f} | j85 {out[tgt]["ev_j85"]:.2f} | j75 {out[tgt]["ev_j75"]:.2f}', flush=True)
        if tgt in hf_map:
            del d
            torch.cuda.empty_cache()

    # lpips
    from stealth import _get_lpips
    loss = _get_lpips(DEV)
    with torch.no_grad():
        lp = float(np.mean([float(loss(x[i:i+1] * 2 - 1, adv[i:i+1].to(DEV) * 2 - 1)) for i in range(N)]))
    out['lpips'] = lp
    print(f'lpips={lp:.4f} total t={time.time()-t0:.0f}s', flush=True)
    json.dump(out, open(ROOT / 'results/physnoise_jpeg.json', 'w'), indent=1)
    print('saved results/physnoise_jpeg.json', flush=True)

if __name__ == '__main__':
    main()
