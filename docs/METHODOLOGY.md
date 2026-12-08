# Methodology

This document describes the measurement protocol end to end. Where it and the
paper disagree, the paper is wrong — this file is maintained against the code.

## Pipeline under test

```
generate → perturb → upload → platform recompression → detector verdict
```

Everything is measured at 256 px. Detectors consume bicubic-resize-to-256 then
center-crop-to-224, normalized to [-1, 1] — the canonical preprocessing of the
deployed in-distribution models. An earlier iteration of the transfer experiment
used a bilinear squash resize instead; that was a bug, it invalidated the first
transfer table, and the correction is documented in docs/REVIEW_LOG.md. All
numbers in the current paper use canonical scoring end to end.

## Detectors

Ten public or public-adjacent detectors plus three trained in-house. The
in-house models (indist, indist2, indistadv) are ResNet-50 binary classifiers
trained on indices 0–79 of the corpora with JPEG/blur/noise augmentation;
indist2 is a second seed of indist; indistadv adds single-step FGSM adversarial
training (disclosed as weak: effectively 4/255 pixel-space budget). Public
models are loaded from Hugging Face with heuristic label resolution — a
disclosed fidelity caveat; one model (commforensic) resolves to a degenerate
0.00 AUROC we attribute to the wrapper rather than the detector.

## Attacks

- **Universal**: 20-step momentum PGD over the 8-surrogate ensemble + CLIP
  anchor, fixed eps 8/255.
- **Imperceptible champion**: adaptive per-image budget controller
  (shrink 0.88 when all surrogates fooled, grow 1.12 otherwise, keep-best,
  cosine-decayed steps, 60 iterations, cap 12/255). Per-term gradient
  normalization gives every member exactly one vote — scalar loss weights are
  mathematically inert under this design, which the paper discloses.
- **Codec-aware variants**: differentiable JPEG (color transform, blocking,
  DCT, quantization STE, IDCT; no chroma subsampling) inside the loop. The
  published rows are identity-BPDA; the STE bake-off measures the difference.
- **Physics basis**: perturbation constrained to camera-noise components
  (Bayer CFA field, color-matrix cross-channel, heteroscedastic shot noise,
  PRNU gain field, row noise, low-frequency residue) — with and without a
  free pixel channel, the factorial that matters.

## Measurements and their definitions

- **evasion**: fraction of fake images scored below the detector's 0.5
  threshold; always reported next to the clean baseline.
- **excess evasion**: attacked evasion minus compression-only evasion at the
  same quality — the attack's true survival contribution.
- **joint coverage**: fraction of images evading every pool detector
  simultaneously — stricter than per-detector marginals, and the honest read
  of "universal."
- **transfer evasion**: attack crafted on surrogate A scored on target B,
  end-to-end through canonical preprocessing.
- **LPIPS**: reported by backbone (VGG unless marked). VGG and AlexNet values
  differ by roughly 5x on these perturbations; never compare across.
- **serialization**: continuous-tensor results are labeled as such; shippable
  results are measured on 8-bit PNG roundtrips.

## Statistics

Wilson or Clopper–Pearson intervals on proportions; McNemar exact tests on
discordant per-image outcomes for paired comparisons; n = 40 eval images per
condition, indices 80–119, never used in training or tuning. Zero counts are
reported with upper bounds, never as "zero." One training seed per transfer
cell — a disclosed limitation.

## The five gates of attack realism (design doc for future work)

1. Crafting pipeline = evaluation pipeline (geometry, dtype, quantization).
2. Shippable artifact measurement (8-bit, and platform codec, not simulation).
3. Joint, not marginal, coverage.
4. Adaptive attack strength appropriate to the defense claimed.
5. Per-image outcomes published, so anyone can recompute our statistics.
