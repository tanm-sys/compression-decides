"""Universal evasion attack: CLIP-anchor feature migration + surrogate ensemble.

Composite of the two strongest unknown-detector strategies (research notes):
1. ForgeryEraser-style CLIP text-anchor attack: pull image embedding toward
   "real photo" anchors, push from "AI-generated" anchors. Transfers to every
   detector built on public CLIP/VLM backbones (SIDA, AIDE, LEGION, Effort...).
2. Diverse-surrogate logit ensemble over bespoke CNN/ViT/Swin detectors,
   covering the non-CLIP tail. indistadv (AT surrogate) boosts transfer.

Uses HF transformers CLIP ViT-L/14 fp16 (same OpenAI weights as univfd uses,
but memory-feasible on a 4GB card).
"""
import sys, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))

import os
DEV = os.environ.get('EVASION_DEVICE', 'cuda' if __import__('torch').cuda.is_available() else 'cpu') if torch.cuda.is_available() else 'cpu'
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

REAL_PROMPTS = [
    'a real photograph', 'an authentic photo taken with a camera',
    'a natural photograph of a real scene', 'an unedited camera photo',
    'a real-world image captured by a photographer',
    'an original photograph, not computer generated',
    'a photo shot on a DSLR camera', 'a candid real photograph',
]
FAKE_PROMPTS = [
    'an AI-generated image', 'a synthetic image created by a diffusion model',
    'a computer-generated image', 'an image created by stable diffusion',
    'an artificially generated picture', 'a fake image made by AI',
    'a rendered image, not a real photograph', 'a GAN-generated face',
]

_clip_cache = {}


def get_clip(device=DEV, fp16=True):
    """HF CLIP ViT-L/14, fp16 on cuda."""
    key = (device, fp16)
    if key not in _clip_cache:
        from transformers import CLIPModel
        m = CLIPModel.from_pretrained(
            'openai/clip-vit-large-patch14',
            torch_dtype=torch.float16 if fp16 and device == 'cuda' else torch.float32)
        for p in m.parameters():
            p.requires_grad_(False)
        m.eval().to(device)
        _clip_cache[key] = m
    return _clip_cache[key]


def _encode_text_anchors(clip_model, prompts, device):
    from transformers import CLIPTokenizer
    tok = CLIPTokenizer.from_pretrained('openai/clip-vit-large-patch14')
    with torch.no_grad():
        batch = tok(prompts, padding=True, return_tensors='pt').to(device)
        out = clip_model.get_text_features(**batch)
        t = getattr(out, 'text_embeds', None)
        if t is None:
            t = out if torch.is_tensor(out) else out.pooler_output
        t = F.normalize(t.float(), dim=-1)
    return t.mean(0, keepdim=True)  # centroid anchor


def build_anchors(device=DEV):
    clip_model = get_clip(device)
    a_real = _encode_text_anchors(clip_model, REAL_PROMPTS, device)
    a_fake = _encode_text_anchors(clip_model, FAKE_PROMPTS, device)
    return a_real, a_fake


def clip_feat(clip_model, x01):
    """CLIP image features from [0,1] images, anti-aliased resize to 224."""
    x = F.interpolate(x01, size=(224, 224), mode='bicubic', align_corners=False, antialias=True)
    mean = torch.tensor(CLIP_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=x.device).view(1, 3, 1, 1)
    x = (x - mean) / std
    x = x.to(next(clip_model.parameters()).dtype)
    out = clip_model.get_image_features(pixel_values=x)
    f = getattr(out, 'image_embeds', None)
    if f is None:
        f = out if torch.is_tensor(out) else out.pooler_output
    return F.normalize(f.float(), dim=-1)


def anchor_loss(clip_model, x_adv, a_real, a_fake):
    f = clip_feat(clip_model, x_adv)
    cos_r = (f * a_real).sum(-1)
    cos_f = (f * a_fake).sum(-1)
    return (cos_f - cos_r).mean()  # minimize: pull to real, push from fake


def universal_attack(x, surrogates=None, a_real=None, a_fake=None,
                     clip_model=None, eps=8 / 255, steps=12, alpha=2 / 255,
                     momentum=1.0, lam_anchor=5.0, device=DEV, verbose=False):
    """MI-FGSM on composite loss: surrogate logits + CLIP anchor migration.

    Per-term gradients are computed sequentially so forward graphs are freed
    immediately; N surrogates + CLIP never coexist in memory.
    """
    x = x.to(device)
    x0 = x.clone()
    if surrogates:
        for s in surrogates:
            for p in s.parameters():
                p.requires_grad_(False)
    if clip_model is None and (a_real is not None or a_fake is not None):
        clip_model = get_clip(device)
    if a_real is None and a_fake is None and clip_model is not None:
        a_real, a_fake = build_anchors(device)
    adv = x0.clone()
    g = torch.zeros_like(x)
    for i in range(steps):
        grad = torch.zeros_like(x)
        terms = []
        if surrogates:
            for s in surrogates:
                adv.requires_grad_(True)
                pf = s.prob_fake(adv)
                l = -torch.log(1 - pf.clamp(max=1 - 1e-6)).mean()
                terms.append(torch.autograd.grad(l, adv)[0].detach())
        if a_real is not None:
            adv.requires_grad_(True)
            la = anchor_loss(clip_model, adv, a_real, a_fake)
            terms.append(lam_anchor * torch.autograd.grad(la, adv)[0].detach())
        # per-term L1 normalization: every surrogate votes equally so no
        # single detector's gradient magnitude can dominate the ensemble
        for t in terms:
            flat = t.flatten(1)
            denom = flat.abs().sum(1, keepdim=True).clamp_min(1e-12)
            grad += (flat / denom).view_as(t)
        grad = F.normalize(grad.flatten(1), p=1, dim=1).reshape(grad.shape)
        g = momentum * g + grad
        # losses are minimization objectives (lower p_fake, closer to real
        # anchor), so descend: subtract alpha * sign(g)
        adv = adv.detach() - alpha * g.sign()
        adv = torch.clamp(x0 + torch.clamp(adv - x0, -eps, eps), 0, 1)
        torch.cuda.empty_cache()
        if verbose and i % 4 == 0:
            print(f'  step {i}', flush=True)
    return adv.detach()
