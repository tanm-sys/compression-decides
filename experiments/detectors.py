"""Unified differentiable detector wrappers.

Every detector exposes forward_logits(x01): x01 float tensor in [0,1] (B,3,H,W).
Positive logit = AI-generated (fake); negative = real.
Resize/crop/normalize are inside forward_logits and differentiable.
"""
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

import os
ROOT = Path(os.environ.get('EVASION_ROOT', Path(__file__).resolve().parent.parent))
TP = ROOT / 'third_party'
import os
DEV = os.environ.get('EVASION_DEVICE', 'cuda' if __import__('torch').cuda.is_available() else 'cpu') if torch.cuda.is_available() else 'cpu'


def resize_bicubic(x, size):
    return F.interpolate(x, size=(size, size), mode='bicubic', align_corners=False, antialias=True)


def center_crop(x, size):
    h, w = x.shape[-2:]
    i = max(0, (h - size) // 2)
    j = max(0, (w - size) // 2)
    return x[:, :, i:i + size, j:j + size]


class BaseDetector(nn.Module):
    name = 'base'
    def prob_fake(self, x01):
        return torch.sigmoid(self.forward_logits(x01))

    @torch.no_grad()
    def score_batch(self, x01, bs=8):
        outs = []
        for i in range(0, x01.shape[0], bs):
            outs.append(self.prob_fake(x01[i:i + bs]).flatten().cpu())
        return torch.cat(outs)


class CNNDet(BaseDetector):
    """Wang et al. CVPR2020 ResNet-50 (blur+jpeg 0.5). Fingerprint detector."""
    name = 'cnndet'

    def __init__(self, device=DEV):
        super().__init__()
        import importlib.util
        spec = importlib.util.spec_from_file_location('resnet_cnndet', TP / 'CNNDetection' / 'networks' / 'resnet.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.model = mod.resnet50(num_classes=1)
        sd = torch.load(TP / 'CNNDetection' / 'weights' / 'blur_jpg_prob0.5.pth',
                        map_location='cpu', weights_only=False)
        if 'model' in sd and isinstance(sd['model'], dict):
            sd = sd['model']
        sd = {k.replace('module.', ''): v for k, v in sd.items()}
        self.model.load_state_dict(sd)
        self.model.eval().to(device)
        self.device = device
        self.register_buffer('mean', torch.tensor([0.5, 0.5, 0.5], device=device).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.5, 0.5, 0.5], device=device).view(1, 3, 1, 1))

    def forward_logits(self, x01):
        x = resize_bicubic(x01, 256)
        x = center_crop(x, 224)
        x = (x - self.mean) / self.std
        return self.model(x).flatten()


class NPRDet(BaseDetector):
    """Tan et al. CVPR2024 - neighboring-pixel-relationship ResNet-50."""
    name = 'npr'

    def __init__(self, device=DEV):
        super().__init__()
        import importlib.util
        spec = importlib.util.spec_from_file_location('resnet_npr', TP / 'NPR-DeepfakeDetection' / 'networks' / 'resnet.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.model = mod.resnet50(num_classes=1)
        sd = torch.load(TP / 'NPR-DeepfakeDetection' / 'NPR.pth', map_location='cpu', weights_only=False)
        if 'model' in sd and isinstance(sd['model'], dict):
            sd = sd['model']
        sd = {k.replace('module.', ''): v for k, v in sd.items()}
        try:
            self.model.load_state_dict(sd, strict=True)
        except Exception:
            missing, unexpected = self.model.load_state_dict(sd, strict=False)
            print('NPR non-strict load; missing:', len(missing), 'unexpected:', len(unexpected))
        self.model.eval().to(device)
        self.device = device
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    def forward_logits(self, x01):
        x = resize_bicubic(x01, 256)
        x = (x - self.mean) / self.std
        out = self.model(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out.flatten()


class UnivFDDet(BaseDetector):
    """Ojha et al. CVPR2023 - CLIP ViT-L/14 features + linear head."""
    name = 'univfd'

    def __init__(self, device=DEV):
        super().__init__()
        sys.path.insert(0, str(TP / 'UniversalFakeDetect'))
        from models.clip_models import CLIPModel
        self.model = CLIPModel('ViT-L/14', num_classes=1)
        sd = torch.load(TP / 'UniversalFakeDetect' / 'pretrained_weights' / 'fc_weights.pth',
                        map_location='cpu', weights_only=False)
        self.model.fc.load_state_dict(sd)
        self.model.eval().to(device)
        self.device = device
        self.register_buffer('mean', torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1))

    def forward_logits(self, x01):
        x = resize_bicubic(x01, 224)
        x = (x - self.mean) / self.std
        out = self.model(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out.flatten()


class HFViTDet(BaseDetector):
    """umm-maybe/AI-image-detector - deployed-style HuggingFace ViT."""
    name = 'hfvit'

    def __init__(self, device=DEV):
        super().__init__()
        from transformers import AutoModelForImageClassification, AutoImageProcessor
        self.model = AutoModelForImageClassification.from_pretrained('umm-maybe/AI-image-detector')
        self.proc = AutoImageProcessor.from_pretrained('umm-maybe/AI-image-detector')
        self.model.eval().to(device)
        self.device = device
        self.id2label = {int(k): str(v).lower() for k, v in getattr(self.model.config, 'id2label', {0: 'real', 1: 'artificial'}).items()}
        print('hfvit labels:', self.id2label)
        mean = getattr(self.proc, 'image_mean', None) or [0.5, 0.5, 0.5]
        std = getattr(self.proc, 'image_std', None) or [0.5, 0.5, 0.5]
        self.size = 224
        s = getattr(self.proc, 'size', None)
        if isinstance(s, dict):
            self.size = s.get('height') or s.get('shortest_edge') or 224
        self.register_buffer('mean', torch.tensor(mean, device=device).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(std, device=device).view(1, 3, 1, 1))

    def forward_logits(self, x01):
        x = resize_bicubic(x01, self.size)
        x = (x - self.mean) / self.std
        logits = self.model(pixel_values=x).logits
        fake_idx = 1
        for k, v in self.id2label.items():
            if 'artificial' in v or 'fake' in v or v in ('ai', 'generated'):
                fake_idx = k
        real_idx = 1 - fake_idx if logits.shape[1] == 2 else 0
        return logits[:, fake_idx] - logits[:, real_idx] if logits.shape[1] == 2 else logits.flatten()


class IndistDet(BaseDetector):
    """Our own ResNet-50 fine-tuned on this dataset's train split with CNNDetection-style
    augmentation - the strongest in-distribution forensic model."""
    name = 'indist'

    def __init__(self, device=DEV):
        super().__init__()
        import torchvision.models as M
        m = M.resnet50(weights=None)
        m.fc = torch.nn.Linear(2048, 1)
        sd = torch.load(ROOT / 'bench' / 'indist_resnet50.pth', map_location='cpu', weights_only=False)
        m.load_state_dict(sd)
        self.model = m.eval().to(device)
        self.device = device
        self.register_buffer('mean', torch.tensor([0.5, 0.5, 0.5], device=device).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.5, 0.5, 0.5], device=device).view(1, 3, 1, 1))

    def forward_logits(self, x01):
        x = resize_bicubic(x01, 256)
        x = center_crop(x, 224)
        x = (x - self.mean) / self.std
        return self.model(x).flatten()


class Indist2Det(IndistDet):
    """Second instance of the in-distribution detector (different seed) - the honest
    black-box surrogate: same architecture/data, different weights."""
    name = 'indist2'

    def __init__(self, device=DEV):
        super().__init__(device=device)
        import torchvision.models as M
        m = M.resnet50(weights=None)
        m.fc = torch.nn.Linear(2048, 1)
        sd = torch.load(ROOT / 'bench' / 'indist2_resnet50.pth', map_location='cpu', weights_only=False)
        m.load_state_dict(sd)
        self.model = m.eval().to(device)


class IndistAdvDet(IndistDet):
    """Adversarially-trained in-distribution detector (online FGSM adv-training)."""
    name = 'indistadv'

    def __init__(self, device=DEV):
        super().__init__(device=device)
        import torchvision.models as M
        m = M.resnet50(weights=None)
        m.fc = torch.nn.Linear(2048, 1)
        sd = torch.load(ROOT / 'bench' / 'indist_adv_resnet50.pth', map_location='cpu', weights_only=False)
        m.load_state_dict(sd)
        self.model = m.eval().to(device)


class SdxlDet(BaseDetector):
    """Organika/sdxl-detector - Swin transformer trained on SDXL images."""
    name = 'sdxldet'

    def __init__(self, device=DEV):
        super().__init__()
        from transformers import AutoModelForImageClassification, AutoImageProcessor
        self.model = AutoModelForImageClassification.from_pretrained('Organika/sdxl-detector')
        self.proc = AutoImageProcessor.from_pretrained('Organika/sdxl-detector')
        self.model.eval().to(device)
        self.device = device
        self.id2label = {int(k): str(v).lower() for k, v in getattr(self.model.config, 'id2label', {}).items()}
        mean = getattr(self.proc, 'image_mean', None) or [0.5, 0.5, 0.5]
        std = getattr(self.proc, 'image_std', None) or [0.5, 0.5, 0.5]
        self.size = 224
        s = getattr(self.proc, 'size', None)
        if isinstance(s, dict):
            self.size = s.get('height') or s.get('shortest_edge') or 224
        self.register_buffer('mean', torch.tensor(mean, device=device).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(std, device=device).view(1, 3, 1, 1))

    def forward_logits(self, x01):
        x = resize_bicubic(x01, self.size)
        x = (x - self.mean) / self.std
        logits = self.model(pixel_values=x).logits
        fake_idx = 0
        for k, v in self.id2label.items():
            if 'artificial' in v or 'fake' in v:
                fake_idx = k
        real_idx = 1 - fake_idx
        return logits[:, fake_idx] - logits[:, real_idx]


def load_detectors(names=None, device=DEV):
    all_cls = {c.name: c for c in [CNNDet, NPRDet, UnivFDDet, HFViTDet, IndistDet, Indist2Det, IndistAdvDet, SdxlDet]}
    names = names or list(all_cls)
    dets = []
    for n in names:
        print(f'loading {n}...', flush=True)
        dets.append(all_cls[n](device=device))
    return dets
