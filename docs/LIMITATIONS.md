# Limitations

This file is the honest boundary of the study. If you cite or build on this
work, read it first.

## Data

- **One generator family at one resolution** for the main corpus (SD-Turbo,
  512² source resized to 256). A second-generator validation set exists
  (SD-1.5, n=76 — a truncated file cost us four images), but the main
  numbers are single-generator.
- **Real photographs are picsum JPEGs of unknown compression history.**
  Fakes are PNGs. Every clean-versus-attacked comparison carries this
  asymmetry; the compression-history confound is bounded by the
  excess-evasion analysis but not eliminated.
- **n = 40 eval images per condition.** Large effects only. A 0/40 count
  means "below 0.089 with 95% confidence," not zero. Several comparisons
  the paper discusses are within noise of each other and say so.
- **Single training seed per transfer-study cell.** Seed and condition are
  confounded; the paired-image statistics capture only half the variance.

## Attack strength

- The compression-adaptive attack is **identity-BPDA through a simplified
  codec** (no chroma subsampling, no integer quantization tables). Table 2's
  codec-aware rows price a weak attacker. If the pick-two frontier is an
  artifact of attack weakness, this is where the artifact lives.
- The minimum-norm controller is a heuristic with a deliberate asymmetric
  shrink/grow ratchet, momentum that is never reset at budget changes, and
  no logged per-image convergence diagnostics.
- fp16 scoring for in-pool public detectors; deployment is fp32. Small
  score differences between reruns exist (a few counts per image).

## Defense evaluation

- The adversarially trained detector is the cheap kind: single-step FGSM at
  effectively 4/255, 20% clean false-positive rate. It demonstrates that a
  careless defense fails, nothing more. The standard battery (multi-restart
  APGD, CW-L2 cost curves, Square Attack) has not been run.
- We did not attack any commercial API. Everything here is public weights
  on consumer hardware.

## Interpretation

- The "pick two" frontier is an empirical observation over the attacks we
  built, not an impossibility theorem. We tried hard and disclose how hard;
  a stronger attacker may shift the frontier.
- Joint coverage (all eight detectors simultaneously) on the shipped
  artifact is 0.70, not the marginal 0.95–1.00 per detector. "Universal"
  means the marginals.
- The transfer decomposition shares the real-image corpus across all
  surrogate/target pairs. Half the decision boundary is shared everywhere;
  the task-versus-data attribution is correspondingly uncertain.
- No human perceptual study. "Invisible" means LPIPS-VGG 0.03 / SSIM 0.99 /
  PSNR ~40 dB, which the perceptual literature treats as indistinguishable
  in practice — not a measured JND.
