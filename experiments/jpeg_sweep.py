"""JPEG quality sweep on the champion adversarial images.
For each quality q: compress champion adv images, score against the working
detector pool; same for clean fakes (baseline). Survival curves + Wilson CIs.
"""
import io, json, sys
import numpy as np
import torch
from pathlib import Path
from PIL import Image

import os
ROOT = Path(os.environ.get('EVASION_ROOT', Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ROOT / 'experiments'))
import os
DEV = os.environ.get('EVASION_DEVICE', 'cuda' if __import__('torch').cuda.is_available() else 'cpu')
QS = [100, 95, 90, 85, 80, 70, 60, 50]
N = 40

def load_imgs(files):
    out = []
    for f in files:
        im = Image.open(f).convert('RGB').resize((256, 256), Image.BICUBIC)
        out.append(torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float() / 255.)
    return torch.stack(out)

def jpeg_round(x, q):
    out = []
    for i in range(len(x)):
        arr = (x[i].permute(1, 2, 0).numpy() * 255).round().astype('uint8')
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, 'JPEG', quality=q)
        buf.seek(0)
        rec = Image.open(buf).convert('RGB')
        out.append(torch.from_numpy(np.asarray(rec)).permute(2, 0, 1).float() / 255.)
    return torch.stack(out)

def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    w = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - w) / d, (c + w) / d)

def main():
    adv_files = sorted((ROOT / 'results/imperc_v1/adv').glob('*.png'))[:N]
    fake_files = sorted((ROOT / 'data/ai').glob('*.png'))[80:80 + N]
    real_files = sorted((ROOT / 'data/real').glob('*.jpg'))[80:80 + N]
    adv0, fake0, real0 = load_imgs(adv_files), load_imgs(fake_files), load_imgs(real_files)
    print(f'loaded {len(adv0)} adv, {len(fake0)} clean fakes, {len(real0)} reals', flush=True)

    from detectors import load_detectors
    from hf_detectors import HFDet
    dets = {}
    for d in load_detectors(['npr', 'indist', 'indistadv', 'hfvit'], device=DEV):
        dets[d.name] = d
    for name, repo in [('smogy_swin', 'Smogy/SMOGY-Ai-images-detector'),
                       ('ateeqq_siglip', 'Ateeqq/ai-vs-human-image-detector'),
                       ('nyuad_3cls', 'NYUAD-ComNets/NYUAD_AI-generated_images_detector'),
                       ('hemgg', 'Hemgg/AI-vs-Real-Image-Detection')]:
        try:
            dets[name] = HFDet(repo, name=name, fp16=True)
        except Exception as e:
            print(f'skip {name}: {e}', flush=True)
    print('detectors loaded:', list(dets.keys()), flush=True)

    results = {}
    for q in QS:
        advq = jpeg_round(adv0, q) if q < 100 else adv0
        fakeq = jpeg_round(fake0, q) if q < 100 else fake0
        realq = jpeg_round(real0, q) if q < 100 else real0
        row = {}
        for name, d in dets.items():
            pa = d.score_batch(advq.to(DEV)).cpu().numpy()
            pf = d.score_batch(fakeq.to(DEV)).cpu().numpy()
            pr = d.score_batch(realq.to(DEV)).cpu().numpy()
            ev_adv = float((pa < 0.5).mean())
            ev_clean = float((pf < 0.5).mean())
            row[name] = dict(ev_adv=ev_adv, ev_clean=ev_clean,
                             pf_adv=float(pa.mean()), pf_clean=float(pf.mean()), pf_real=float(pr.mean()),
                             ci=[round(x, 3) for x in wilson(int((pa < 0.5).sum()), len(pa))])
        evs = [row[n]['ev_adv'] for n in row]
        row['pool_min'] = min(evs)
        row['pool_mean'] = sum(evs) / len(evs)
        results[str(q)] = row
        print(f'q{q}: pool_min_ev={min(evs):.2f} mean={sum(evs)/len(evs):.2f}', flush=True)

    out = ROOT / 'results/jpeg_sweep.json'
    json.dump(results, open(out, 'w'), indent=1)
    print('saved', out, flush=True)

if __name__ == '__main__':
    main()
