# Index of results

Every quantitative claim in the paper, its artifact, and the script that
regenerates it. If a number you need is not here, it is not a result — treat
it as commentary.

## Coverage and imperceptibility

| claim | value | artifact | script |
|---|---|---|---|
| pool evasion, continuous (marginals) | 0.95–1.00 | `imperc_v1/coverage.json` | `experiments/coverage_eval.py` |
| joint coverage, shipped PNGs | 0.70 (28/40) | measured on `imperc_v1/adv/` | per-image scoring, see REVIEW_LOG |
| champion perceptual cost | LPIPS-VGG 0.031 / Alex 0.006 | `methodology_artifacts.json` | `experiments/methodology_artifacts.py` |
| SSIM / PSNR of champion | 0.986 / 40 dB | `imperc_v1/coverage.json` | `experiments/coverage_eval.py` |
| held-out same-family transfer (indist2) | 0.40 champion / higher deep-margin | `imperc_v1/coverage.json` | `experiments/coverage_eval.py` |
| LOFO: ResNet targets without ResNet surrogates | 0/40 (upper 0.09) | `lofo_resnet.json` | `experiments/lofo_resnet.py` |
| anchor-only attack | evades nothing | `npr_noclip_transfer.json` | `experiments/npr_noclip.py` |
| random-noise control @3/255 | never exceeds clean baselines | `q1_controls.json` | `experiments/q1_controls.py` |
| disjoint-prompt validation (never tuned) | 1.00 pool marginals | `gen2_validation.json` | `experiments/gen2_validation.py` |

## Compression

| claim | value | artifact | script |
|---|---|---|---|
| worst-case evasion q100 (PNG, bit-exact) | 0.78 | `jpeg_sweep.json` | `experiments/jpeg_sweep.py` |
| worst-case q95 / q90–q50 | 0.03 / 0.00 | `jpeg_sweep.json` | same |
| NPR excess evasion q95/q85 | −0.05 | `excess_evasion.json` | `analysis/excess_evasion.py` |
| weak-ViT excess survival q85 | 0.45–0.60 | `excess_evasion.json` | same |
| output-difference norm ratio q85 | 1.67× | `mech_estimand.json` | `experiments/mech_estimand.py` |
| cosine alignment after q85 / q95 | 0.33 / 0.48 | `mech_estimand.json` | same |
| random-noise alignment control | 0.17 ± 0.07 | `methodology_artifacts.json` | `experiments/methodology_artifacts.py` |
| DCT radial band energy low/mid/high | 12% / 23% / 48% | `methodology_artifacts.json` | same |

## Transfer (canonical pipeline)

| surrogate → indist | transfer | artifact |
|---|---|---|
| indist (white-box control) | 1.000 | `transfer_canonical.json` |
| indist2 same data, diff seed | 0.900 | same |
| indist3a disjoint prompts | 0.700 | same |
| indist3b SD-1.5 generator | 0.450 | same |
| NPR backbone-only | 0.000 | `npr_noclip_transfer.json` |
| McNemar same-vs-disjoint / same-vs-diffgen / disjoint-vs-diffgen | p = 0.022 / <0.0001 / 0.002 | `mcnemar_canonical.json` + `analysis/mcnemar.py` |

## Physics basis factorial

| arm | indist | indistadv | npr | hfvit | artifact |
|---|---|---|---|---|---|
| pure 8-coefficient basis | 0.00 | 0.00 | 0.55 | 0.50 | `physnoise_pure.json` |
| + free pixel channel | 1.00 | 0.93 | 0.90 | 1.00 | same |

## Codec-aware attacks

| arm | joint coverage q100/q95/q85/q75/q50 | artifact |
|---|---|---|
| identity-BPDA (n=12) | 0.00 / 0.00 / 0.00 / 0.00 / 0.00 | `ste_vs_bpda.json` |
| true STE chaining (n=12) | 0.08 / 0.00 / 0.00 / 0.00 / 0.00 | same |
| compressed-real control: reals fp q100–q75 | 0.00–0.07 | `compressed_real_control.json` |
| compressed-real control: clean-fake pf q100→q75 | 0.79 → 0.08 | same |

## Detector census

Table 1 values come from `imperc_v1/coverage.json` and `q1_controls.json`;
per-detector AUROC, clean evasion, and under-attack evasion are all in the
artifacts with no further processing.
