# Reproducing the results

Every number in the paper traces to a JSON artifact in `results/` and a script
that regenerates it. This page is the map.

## Environment

- Python 3.12, PyTorch 2.5.1 (CUDA build), one consumer GPU with 4 GB VRAM is
  sufficient — that is what the entire study ran on.
- `pip install torch torchvision numpy pillow lpips transformers open-clip-torch scipy`
- Public detectors download automatically from Hugging Face on first use
  (pinned revisions are listed in `docs/REPRODUCIBILITY_NOTES.md` — verify
  before trusting numbers; HF model cards can change silently).
- NPR requires the weights and code of
  [Tan et al.'s NPR-DeepfakeDetection](https://github.com/chuangchuangtan/NPR-DeepfakeDetection)
  under `third_party/`.

## The corpus

- `data/ai/`: 120 images generated with SD-Turbo (single-step diffusion),
  prompts and seeds in `experiments/gen_disjoint.py`; `data/ai_gen2/` and
  `data/ai_sd15/` are the disjoint-prompt validation sets.
- `data/real/`: 120 photographs from picsum.photos. These are JPEGs of unknown
  compression history — a confound we disclose rather than hide; see
  `docs/LIMITATIONS.md`.
- Train/eval split: indices 0–79 train detectors, 80–119 evaluate attacks.
  No attack was tuned on the eval indices.

## Core measurements

| paper claim | artifact | regenerating script |
|---|---|---|
| detector census (Table 1) | `results/imperc_v1/coverage.json` | `experiments/coverage_eval.py` |
| adaptive-budget champion floor | `results/imperc_v1/coverage.json` | `experiments/stealth.py` |
| JPEG survival curves (Fig. 6) | `results/jpeg_sweep.json` | `experiments/jpeg_sweep.py` |
| excess-evasion decomposition | `results/excess_evasion.json` | one-liner over jpeg_sweep (in `analysis/`) |
| transfer decomposition (Table 3) | `results/transfer_canonical.json` | `experiments/transfer_canonical.py` |
| LOFO causal test | `results/lofo_resnet.json` | `experiments/lofo_resnet.py` |
| NPR-only backbone control | `results/npr_noclip_transfer.json` | `experiments/npr_noclip.py` |
| STE vs identity-BPDA bake-off | `results/ste_vs_bpda.json` | `experiments/ste_vs_bpda.py` |
| physics basis factorial | `results/physnoise_pure.json` | `experiments/physnoise_pure.py` |
| mechanism estimand | `results/mech_estimand.json` | `experiments/mech_estimand.py` |
| mechanism null control + DCT bands + LPIPS backbones | `results/methodology_artifacts.json` | `experiments/methodology_artifacts.py` |
| disjoint-prompt validation | `results/gen2_validation.json` | `experiments/gen2_validation.py` |
| random-noise controls | `results/q1_controls.json` | `experiments/q1_controls.py` |

## Quick verification path

```bash
# CPU, seconds: mechanism estimand + null control + DCT bands + LPIPS backbones
python experiments/methodology_artifacts.py
python experiments/mech_estimand.py
# analysis derivations
python analysis/excess_evasion.py
python analysis/mcnemar.py
```

## Reading an artifact

All JSON artifacts use the same vocabulary: `ev_adv` is the fraction of
attacked images scored as real (evasion), `ev_clean` the same for unmodified
fakes (the baseline you must subtract mentally), `pf_*` mean fake-probability.
`excess evasion` is `ev_adv - ev_clean` at matched compression. Unless marked
otherwise, scoring is through the canonical detector preprocessing
(bicubic resize to 256 px, center crop to 224).

## Compute budget

The full reproduction is roughly 3–4 GPU-hours on a 4 GB card. The cheap
verification subset (census, JPEG sweep on existing adversarials, mechanism
estimand, excess evasion) runs in under an hour. The detector training runs
(`train_indist*.py`) are the most expensive single pieces.
