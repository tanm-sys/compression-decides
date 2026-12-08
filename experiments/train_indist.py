"""Train an in-distribution detector on our own dataset (files 0-79 per class).

Mirrors CNNDetection/UnivFD protocol: strong augmentation (flip, random JPEG,
random blur, random resize-crop) so the detector learns generator artifacts,
not image content. ResNet-50 ImageNet-pretrained backbone.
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
import os
DEV = os.environ.get('EVASION_DEVICE', 'cuda' if __import__('torch').cuda.is_available() else 'cpu')

import sys as _sys
TRAIN_END = 80  # images 0-79 train; 80+ held out for attack eval
EPOCHS = 20
BS = 16
SEED = int(_sys.argv[1]) if len(_sys.argv) > 1 else 0
OUTNAME = _sys.argv[2] if len(_sys.argv) > 2 else 'indist_resnet50.pth'


class DS(Dataset):
    def __init__(self):
        self.items = []
        fake = sorted((ROOT / 'data/ai').glob('*.png'))[:TRAIN_END]
        real = sorted((ROOT / 'data/real').glob('*.jpg'))[:TRAIN_END]
        self.items = [(f, 1) for f in fake] + [(f, 0) for f in real]
        self.tf = T.Compose([
            T.RandomResizedCrop(224, scale=(0.6, 1.0)),
            T.RandomHorizontalFlip(),
        ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        f, y = self.items[i]
        img = Image.open(f).convert('RGB')
        img = self.tf(img)
        # random jpeg (CNNDetection protocol: prob 0.5, wide quality range)
        if random.random() < 0.5:
            import io
            buf = io.BytesIO()
            img.save(buf, 'JPEG', quality=random.randint(30, 95))
            buf.seek(0)
            img = Image.open(buf).convert('RGB')
        # random blur (prob 0.5)
        if random.random() < 0.5:
            img = img.filter(__import__('PIL.ImageFilter', fromlist=['GaussianBlur']).GaussianBlur(random.uniform(0.1, 3.0)))
        # random noise injection for robustness
        if random.random() < 0.2:
            arr = np.asarray(img).astype('float32') + np.random.randn(*np.asarray(img).shape).astype('float32') * random.uniform(2, 8)
            img = Image.fromarray(np.clip(arr, 0, 255).astype('uint8'))
        x = T.ToTensor()(img)
        x = T.Normalize([0.5] * 3, [0.5] * 3)(x)
        return x, y


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    ds = DS()
    dl = DataLoader(ds, batch_size=BS, shuffle=True, num_workers=4, drop_last=True)
    model = M.resnet50(weights='IMAGENET1K_V2')
    model.fc = nn.Linear(2048, 1)
    model.cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * len(dl))
    for ep in range(EPOCHS):
        model.train()
        tot, cor = 0, 0
        for x, y in dl:
            x, y = x.cuda(), y.float().cuda()
            lg = model(x).flatten()
            loss = F.binary_cross_entropy_with_logits(lg, y)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += len(y); cor += ((lg > 0).float() == y).sum().item()
        print(f'epoch {ep} acc={cor/tot:.3f}', flush=True)
    # eval on held-out
    model.eval()
    fake = sorted((ROOT / 'data/ai').glob('*.png'))[TRAIN_END:]
    real = sorted((ROOT / 'data/real').glob('*.jpg'))[TRAIN_END:]
    tf = T.Compose([T.CenterCrop(224), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])
    def score(files):
        outs = []
        with torch.no_grad():
            for f in files:
                x = tf(Image.open(f).convert('RGB')).unsqueeze(0).cuda()
                outs.append(float(torch.sigmoid(model(x))))
        return np.array(outs)
    pf, pr = score(fake), score(real)
    acc_f = (pf > 0.5).mean(); acc_r = (pr < 0.5).mean()
    print(f'heldout fake detection rate={acc_f:.3f} real correct={acc_r:.3f}')
    print(f'fake prob mean={pf.mean():.3f} real prob mean={pr.mean():.3f}')
    (ROOT / 'bench').mkdir(exist_ok=True)
    torch.save(model.state_dict(), ROOT / 'bench' / OUTNAME)
    print('saved bench/' + OUTNAME)


if __name__ == '__main__':
    main()
