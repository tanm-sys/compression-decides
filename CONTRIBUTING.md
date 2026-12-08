# Contributing

Contributions are welcome, with one request: this repository's value is
measurement integrity. If you report numbers, report what you measured,
not what you hoped to measure.

## What would help most

- **Compression-adaptive attacks done right.** Our codec-aware attack is
  identity-BPDA through a simplified differentiable JPEG. A proper
  straight-through estimator with chroma subsampling, integer quantization
  tables, and expectation-over-transformation would directly measure
  whether the pick-two frontier is real or an artifact of weak attacks.
  This is the single most valuable contribution available.
- **The factorial transfer study.** Disjoint real corpora, multiple
  training seeds per cell, detector-native preprocessing. Our
  single-seed cells are honest about their limits; a properly powered
  replication would settle them.
- **Adaptive evaluation of the defended detector.** Multi-restart APGD,
  minimum-norm cost curves, a competently implemented score-based attack.
- **Platform transformation chains.** Real upload-download cycles through
  actual platforms, not just quality-matched JPEG.

## Ground rules

1. Every number in a pull request needs an artifact: a JSON, a log, a
   script that regenerates it.
2. Disclose confounds in the same breath as results. If your surrogate
   shares data with the target, say so in the table.
3. No claims beyond the measurement. "This detector is broken" requires
   evidence the wrapper is not.
4. Per-image outcomes, not just marginals, wherever feasible.
