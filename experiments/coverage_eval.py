"""Coverage evaluation: craft adv images once, score across the FULL detector zoo.

Zoo = our original 8 (surrogates+heldouts) + ~10 new HF detectors never used
in the attack. The honest test of "works on every detector possible."
"""
import sys, os, json, gc, argparse
import numpy as np
import torch
from PIL import Image
from pathlib import Path

import os
ROOT = Path(os.environ.get('EVASION_ROOT', Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ROOT / 'experiments'))


def load_images(files, size=256):
    imgs = []
    for f in files:
        img = Image.open(f).convert('RGB').resize((size, size), Image.BICUBIC)
        imgs.append(torch.from_numpy(np.asarray(img, dtype='float32') / 255.).permute(2, 0, 1))
    return torch.stack(imgs)


def auroc(pos, neg):
    s = np.concatenate([pos, neg])
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


# ---- old detector zoo via poc.detectors ----
def load_legacy(name, device):
    import detectors as D
    return D.load_detectors([name], device)[0]


# ---- new HF zoo ----
HF_ZOO = [
    ('ateeqq_siglip', 'Ateeqq/ai-vs-human-image-detector'),
    ('commforensic', 'buildborderless/CommunityForensics-DeepfakeDet-ViT'),
    ('prithiv2', 'prithivMLmods/Deep-Fake-Detector-v2-Model'),
    ('dima806', 'dima806/deepfake_vs_real_image_detection'),
    ('smogy_swin', 'Smogy/SMOGY-Ai-images-detector'),
    ('nyuad_3cls', 'NYUAD-ComNets/NYUAD_AI-generated_images_detector'),
    ('siglip2_3cls', 'prithivMLmods/AI-vs-Deepfake-vs-Real-Siglip2'),
    ('dima806_v2', 'dima806/ai_vs_real_image_detection'),
    ('hemgg', 'Hemgg/AI-vs-Real-Image-Detection'),
]

LEGACY_ZOO = ['cnndet', 'npr', 'univfd', 'hfvit', 'sdxldet', 'indist', 'indist2', 'indistadv']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--attack', default='universal', choices=['universal', 'anchor', 'logit', 'minnorm'])
    ap.add_argument('--thresh', type=float, default=0.4)
    ap.add_argument('--gamma', type=float, default=0.12)
    ap.add_argument('--eps', type=float, default=8 / 255)
    ap.add_argument('--steps', type=int, default=12)
    ap.add_argument('--lam', type=float, default=5.0)
    ap.add_argument('--surrogates', default='npr,indist,indistadv,hfvit')
    ap.add_argument('--n', type=int, default=40)
    ap.add_argument('--out', default='results/universal_coverage')
    ap.add_argument('--only-score', default=None, help='skip attack, score images dir')
    args = ap.parse_args()
    dev = 'cuda'

    files_f = sorted((ROOT / 'data/ai').glob('*.png'))[80:80 + args.n]
    files_r = sorted((ROOT / 'data/real').glob('*.jpg'))[80:80 + args.n]
    xf, xr = load_images(files_f), load_images(files_r)

    outdir = ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)

    if args.only_score:
        adv = load_images(sorted(Path(args.only_score).glob('*.png'))[:args.n])
        xf_gpu = xf.to(dev)
    else:
        # ---------- craft adversarial images ----------
        from universal import universal_attack, get_clip, build_anchors
        surr_names = [s for s in args.surrogates.split(',') if s]
        surrogates = []
        if args.attack != 'anchor':
            hf_map = {n: r for n, r in HF_ZOO}
            from hf_detectors import HFDet
            for s in surr_names:
                if s in hf_map:
                    surrogates.append(HFDet(hf_map[s], name=s, fp16=True))
                else:
                    surrogates.append(load_legacy(s, dev))
        a_real = a_fake = None
        clip_model = None
        if args.attack in ('universal', 'anchor', 'minnorm'):
            clip_model = get_clip(dev)
            a_real, a_fake = build_anchors(dev)
        xf_gpu = xf.to(dev)
        chunks = []
        if args.attack == 'minnorm':
            from stealth import minnorm_attack
            for ci in range(xf_gpu.shape[0]):
                chunks.append(minnorm_attack(
                    xf_gpu[ci:ci + 1], surrogates=surrogates, a_real=a_real, a_fake=a_fake,
                    clip_model=clip_model, eps=args.eps, max_steps=args.steps,
                    thresh=args.thresh, gamma=args.gamma))
                print(f'attack img {ci + 1}/{xf_gpu.shape[0]} done', flush=True)
        else:
            for ci in range(0, xf_gpu.shape[0], 2):
                chunks.append(universal_attack(
                    xf_gpu[ci:ci + 2], surrogates=surrogates, a_real=a_real, a_fake=a_fake,
                    clip_model=clip_model, eps=args.eps, steps=args.steps,
                    lam_anchor=args.lam))
                print(f'attack chunk {ci//4 + 1}/{(xf_gpu.shape[0] + 3)//4} done', flush=True)
        adv = torch.cat(chunks)
        # save adv images
        adir = outdir / 'adv'
        adir.mkdir(exist_ok=True)
        arr = (adv.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255).astype('uint8')
        for i, a in enumerate(arr):
            Image.fromarray(a).save(adir / f'adv_{i:03d}.png')
        lp = float(((adv - xf_gpu).abs()).max())
        import lpips
        lpnet = lpips.LPIPS(net='vgg')
        lpv = float(lpnet((xf_gpu * 2 - 1).cpu(), (adv * 2 - 1).cpu()).mean())
        print(f'METRIC adv_maxdiff={lp:.4f} lpips={lpv:.4f}')
        # free attack memory
        for s in surrogates:
            del s
        del surrogates, clip_model
        _clip_free()
        gc.collect(); torch.cuda.empty_cache()
        adv = adv.cpu()

    results = {}
    xr_gpu = xr.to(dev)
    # ---------- score legacy zoo ----------
    for name in LEGACY_ZOO:
        try:
            d = load_legacy(name, dev)
            pc_f = d.score_batch(xf_gpu).cpu().numpy()
            pa_f = d.score_batch(adv.to(dev)).cpu().numpy()
            pr = d.score_batch(xr_gpu).cpu().numpy()
            results[name] = dict(clean_auroc=auroc(pc_f, pr), adv_auroc=auroc(pa_f, pr),
                                 clean_ev=float((pc_f < 0.5).mean()), adv_ev=float((pa_f < 0.5).mean()),
                                 pfake_clean=float(pc_f.mean()), pfake_adv=float(pa_f.mean()))
            del d
        except Exception as e:
            results[name] = dict(error=repr(e)[:150])
        gc.collect(); torch.cuda.empty_cache()
        print(name, results[name])

    # ---------- score HF zoo ----------
    from hf_detectors import HFDet
    hf_map = {n: r for n, r in HF_ZOO}
    surr_set = set(args.surrogates.split(','))
    for name, repo in HF_ZOO:
        try:
            d = HFDet(repo, name=name, fp16=(name in surr_set))
            pc_f = d.score_batch(xf_gpu).cpu().numpy()
            pa_f = d.score_batch(adv.to(dev)).cpu().numpy()
            pr = d.score_batch(xr_gpu).cpu().numpy()
            results[name] = dict(clean_auroc=auroc(pc_f, pr), adv_auroc=auroc(pa_f, pr),
                                 clean_ev=float((pc_f < 0.5).mean()), adv_ev=float((pa_f < 0.5).mean()),
                                 pfake_clean=float(pc_f.mean()), pfake_adv=float(pa_f.mean()))
            del d
        except Exception as e:
            results[name] = dict(error=repr(e)[:150])
        gc.collect(); torch.cuda.empty_cache()
        print(name, results[name])

    meta = dict(attack=args.attack, eps=args.eps, steps=args.steps, lam=args.lam,
                surrogates=args.surrogates, n=args.n)
    with open(outdir / 'coverage.json', 'w') as f:
        json.dump(dict(meta=meta, results=results), f, indent=2)
    print('WROTE', outdir / 'coverage.json')


def _clip_free():
    import universal
    universal._clip_cache.clear()


if __name__ == '__main__':
    main()
