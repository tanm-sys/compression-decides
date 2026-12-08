"""Generate disjoint-prompt sd-turbo fakes (ai_gen2) and SD-1.5 fakes (ai_sd15)
for the disjoint-data surrogate experiment. Different subjects than the main corpus."""
import sys, torch
from pathlib import Path
from diffusers import AutoPipelineForText2Image

import os
ROOT = Path(os.environ.get('EVASION_ROOT', Path(__file__).resolve().parent.parent))

PROMPTS2 = [
    "a subway train arriving at an underground platform, motion blur",
    "fresh blueberries in a ceramic bowl, overhead shot",
    "a suspension bridge in fog at dawn, minimal",
    "portrait of a ballet dancer mid-leap in studio, dramatic lighting",
    "a coral reef with tropical fish, underwater photography",
    "rusty tractor in a wheat field at harvest, rural documentary",
    "espresso machine steaming in a busy cafe, shallow depth",
    "a mountain lake mirror reflection at sunrise, landscape",
    "street musicians playing jazz in new orleans, candid",
    "a redwood forest canopy from below, wide angle",
    "homemade pizza with basil on a wooden board, food photography",
    "an alpine village in snowfall at dusk, cozy lights",
    "a cheetah running across savanna, action wildlife",
    "open-air fish market in istanbul, documentary colors",
    "a typewriter on a wooden desk with papers, moody light",
    "kayaker navigating rapids in a canyon, action sports",
    "greenhouse interior with rows of tomato plants",
    "a violin resting on sheet music, still life",
    "desert dunes with camel caravan shadows, golden light",
    "a chemistry lab bench with glassware and colored liquids",
]

def gen_turbo(n=80):
    outdir = ROOT / 'data/ai_gen2'
    outdir.mkdir(parents=True, exist_ok=True)
    existing = len(list(outdir.glob('*.png')))
    if existing >= n:
        print('turbo already done', flush=True); return
    pipe = AutoPipelineForText2Image.from_pretrained(
        'stabilityai/sd-turbo', torch_dtype=torch.float16, variant='fp16')
    pipe.to('cuda')
    pipe.set_progress_bar_config(disable=True)
    for i in range(existing, n):
        g = torch.Generator('cuda').manual_seed(7000 + i)
        img = pipe(PROMPTS2[i % len(PROMPTS2)], num_inference_steps=4,
                   guidance_scale=0.0, width=512, height=512, generator=g).images[0]
        img.save(outdir / f'gen2_{i:04d}.png')
        if i % 20 == 0: print(f'turbo {i}/{n}', flush=True)
    del pipe; torch.cuda.empty_cache()
    print('turbo done', flush=True)

def gen_sd15(n=80):
    outdir = ROOT / 'data/ai_sd15'
    outdir.mkdir(parents=True, exist_ok=True)
    existing = len(list(outdir.glob('*.png')))
    if existing >= n:
        print('sd15 already done', flush=True); return
    pipe = AutoPipelineForText2Image.from_pretrained(
        'stable-diffusion-v1-5/stable-diffusion-v1-5', torch_dtype=torch.float16, variant='fp16')
    pipe.to('cuda')
    pipe.set_progress_bar_config(disable=True)
    pipe.enable_attention_slicing()
    for i in range(existing, n):
        g = torch.Generator('cuda').manual_seed(9000 + i)
        img = pipe(PROMPTS2[i % len(PROMPTS2)], num_inference_steps=25,
                   guidance_scale=7.5, width=512, height=512, generator=g).images[0]
        img.save(outdir / f'sd15_{i:04d}.png')
        if i % 10 == 0: print(f'sd15 {i}/{n}', flush=True)
    del pipe; torch.cuda.empty_cache()
    print('sd15 done', flush=True)

if __name__ == '__main__':
    gen_turbo()
    gen_sd15()
