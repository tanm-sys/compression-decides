"""Generic HuggingFace image-classification detector wrapper.

Multi-class aware: prob_fake = sum of softmax probs over fake-labeled classes.
forward_logits returns log(p_fake/p_real) usable for gradient attacks.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import os
DEV = os.environ.get('EVASION_DEVICE', 'cuda' if __import__('torch').cuda.is_available() else 'cpu') if torch.cuda.is_available() else 'cpu'

FAKE_WORDS = {'ai', 'artificial', 'fake', 'deepfake', 'generated', 'sd', 'dalle', 'aigc', 'synthetic', 'ai image'}
REAL_WORDS = {'real', 'human', 'hum', 'real image', 'realism', 'natural', 'authentic'}


def resize_bicubic(x, size):
    return F.interpolate(x, size=(size, size), mode='bicubic', align_corners=False, antialias=True)


class HFDet(nn.Module):
    def __init__(self, repo, name=None, device=DEV, fp16=False):
        super().__init__()
        from transformers import AutoModelForImageClassification, AutoImageProcessor
        self.repo = repo
        self.name = name or repo.split('/')[-1][:12]
        self.model = AutoModelForImageClassification.from_pretrained(
            repo, torch_dtype=torch.float16 if fp16 else torch.float32)
        try:
            self.proc = AutoImageProcessor.from_pretrained(repo)
        except Exception:
            self.proc = AutoImageProcessor.from_pretrained('google/vit-base-patch16-224')
        self.model.eval().to(device)
        self.device = device
        cfg = self.model.config
        self.id2label = {int(k): str(v).lower() for k, v in getattr(cfg, 'id2label', {}).items()}
        n_out = cfg.num_labels if hasattr(cfg, 'num_labels') else len(self.id2label) or 2
        self.fake_idx, self.real_idx = self._resolve_labels(n_out)
        mean = getattr(self.proc, 'image_mean', None) or [0.5, 0.5, 0.5]
        std = getattr(self.proc, 'image_std', None) or [0.5, 0.5, 0.5]
        self.size = int(getattr(cfg, 'image_size', 0) or 224)
        s = getattr(self.proc, 'size', None)
        if isinstance(s, dict) and (s.get('height') or s.get('shortest_edge')):
            psize = s.get('height') or s.get('shortest_edge')
            if not getattr(cfg, 'image_size', 0):
                self.size = int(psize)
        self.register_buffer('mean', torch.tensor(mean, device=device).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(std, device=device).view(1, 3, 1, 1))
        print(f'{self.name}: {self.repo} arch={self.model.config.model_type} labels={self.id2label} fake_idx={self.fake_idx}')

    def _resolve_labels(self, n_out):
        fake_idx, real_idx = [], []
        for k, v in self.id2label.items():
            vl = v.strip().lower()
            if vl in REAL_WORDS or 'real' in vl or 'human' in vl or 'authentic' in vl:
                real_idx.append(k)
            elif vl in FAKE_WORDS or 'ai' == vl or 'fake' in vl or 'deepfake' in vl or vl in ('sd', 'dalle', 'aigc'):
                fake_idx.append(k)
        if not fake_idx and n_out >= 2:
            fake_idx = [0]  # convention fallback observed across HF detectors
        if not real_idx and n_out >= 2:
            real_idx = [1] if fake_idx == [0] else [0]
        return fake_idx, real_idx

    def prob_fake(self, x01):
        x = resize_bicubic(x01, self.size)
        x = (x - self.mean) / self.std
        x = x.to(next(self.model.parameters()).dtype)
        logits = self.model(pixel_values=x).logits.float()
        p = torch.softmax(logits, -1)
        if len(self.fake_idx) == 1:
            return p[:, self.fake_idx[0]]
        return p[:, self.fake_idx].sum(-1)

    def forward_logits(self, x01):
        pf = self.prob_fake(x01).clamp(1e-6, 1 - 1e-6)
        return torch.log(pf / (1 - pf))

    @torch.no_grad()
    def score_batch(self, x01, bs=8):
        outs = []
        for i in range(0, x01.shape[0], bs):
            outs.append(self.prob_fake(x01[i:i + bs]).flatten().cpu())
        return torch.cat(outs)
