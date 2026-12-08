"""Train in-distribution detector on an arbitrary fake corpus (for disjoint-data surrogates).
Usage: train_variant.py <seed> <outname> <fake_dir> <fake_glob>
"""
import sys, torch, numpy as np, random
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
import torchvision.transforms as T
import torchvision.models as M
from torch.utils.data import Dataset, DataLoader

import os
ROOT = Path(os.environ.get('EVASION_ROOT', Path(__file__).resolve().parent.parent))
SEED = int(sys.argv[1]); OUTNAME = sys.argv[2]
FAKE_DIR = sys.argv[3]; GLOB = sys.argv[4]

class DS(Dataset):
    def __init__(self):
        fake = sorted((ROOT / FAKE_DIR).glob(GLOB))[:80]
        real = sorted((ROOT / 'data/real').glob('*.jpg'))[:80]
        self.items = [(f, 1) for f in fake] + [(f, 0) for f in real]
        print(f'train items: {len(fake)} fake + {len(real)} real', flush=True)
        self.tf = T.Compose([T.RandomResizedCrop(224, scale=(0.6, 1.0)), T.RandomHorizontalFlip()])
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        import io
        f, y = self.items[i]
        img = Image.open(f).convert('RGB')
        img = self.tf(img)
        if random.random() < 0.5:
            buf = io.BytesIO()
            img.save(buf, 'JPEG', quality=random.randint(30, 95)); buf.seek(0)
            img = Image.open(buf).convert('RGB')
        if random.random() < 0.5:
            img = T.GaussianBlur(5, sigma=(0.1, 1.5))(img)
        x = T.Normalize([0.5] * 3, [0.5] * 3)(T.ToTensor()(img))
        return x, y

def main():
    torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)
    ds = DS()
    dl = DataLoader(ds, batch_size=16, shuffle=True, num_workers=4, drop_last=True)
    model = M.resnet50(weights='IMAGENET1K_V2')
    model.fc = nn.Linear(2048, 1)
    model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20 * len(dl))
    for ep in range(20):
        model.train()
        tot, cor = 0, 0
        for x, y in dl:
            x, y = x.cuda(), y.float().cuda()
            lg = model(x).flatten()
            loss = F.binary_cross_entropy_with_logits(lg, y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += len(y); cor += ((lg > 0).float() == y).sum().item()
        if ep % 5 == 0: print(f'epoch {ep} acc={cor/tot:.3f}', flush=True)
    model.eval()
    fake = sorted((ROOT / 'data/ai').glob('*.png'))[80:]
    real = sorted((ROOT / 'data/real').glob('*.jpg'))[80:]
    tf = T.Compose([T.CenterCrop(224), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
    def score(files):
        outs = []
        with torch.no_grad():
            for f in files:
                x = tf(Image.open(f).convert('RGB')).unsqueeze(0).cuda()
                outs.append(float(torch.sigmoid(model(x))))
        return np.array(outs)
    pf, pr = score(fake), score(real)
    print(f'DETECTION heldout sd-turbo: rate={(pf > 0.5).mean():.3f} pf_mean={pf.mean():.3f} real_correct={(pr < 0.5).mean():.3f}', flush=True)
    torch.save(model.state_dict(), ROOT / 'bench' / OUTNAME)
    print('saved bench/' + OUTNAME, flush=True)

if __name__ == '__main__':
    main()
