<div align="center">

# compression-decides

## Imperceptible, universal, or surviving: pick two

**we broke 8/8 ai-generated-image detectors with noise you can't see. then one jpeg round killed the whole attack — turns out the codec is the real detector. this repo measures why.**

[📄 Read the paper](paper/paper.md) ([PDF](paper/paper.pdf)) · [📊 Results index](docs/RESULTS.md) · [🔬 Reproduce](docs/REPRODUCE.md) · [🧪 Review log](docs/REVIEW_LOG.md) · [⚠️ Limitations](docs/LIMITATIONS.md)

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](requirements.txt)
[![artifacts](https://img.shields.io/badge/results-15%20JSON%20artifacts-green.svg)](results/)
[![review panel](https://img.shields.io/badge/adversarial%20reviewers-5-orange.svg)](docs/REVIEW_LOG.md)

</div>

---

We tested every AI-generated-image detector we could get running — the best public
models on Hugging Face, the strongest defense we could train — and every one of
them falls to a per-image perturbation that moves a typical pixel by **three intensity levels out of 255**.
Invisible. Then we did what no evasion paper we know of does: we recompressed the
attacked images once, the way every social platform does to every uploaded image,
and measured again.

**The attack is dead at JPEG quality 95.** Not because compression erases the
perturbation — it doesn't, the energy survives — but because 8×8-block quantization
scrambles the precise direction the evasion depends on. And here is the part that
should worry both sides: the same compression round that restores some detectors
*permanently destroys others*, because pixel-forensic detectors read exactly the
structure JPEG quantization erases. The platform's recompression pipeline is
simultaneously the best defense and a denial-of-service attack on detection, and
which one it is depends entirely on whether the detector trained on compressed images.

<p align="center">
<img src="paper/figures/fig_jpegsurvival.png" width="700" alt="Evasion collapses under one JPEG round for augmentation-trained detectors; pixel-forensic detectors are degraded by compression itself">
</p>

## The results in one table

| question we asked | answer | evidence |
|---|---|---|
| Can one perturbation defeat every working detector? | Yes in continuous space (marginals 0.95–1.00); **0.70 joint** as a shipped PNG | `results/imperc_v1/` |
| How invisible can it be? | median **3/255** worst-pixel, LPIPS-VGG 0.031, SSIM 0.99 | `results/imperc_v1/coverage.json` |
| Does it survive platform recompression? | **No.** 0.78 at PNG, 0.03 at q95, 0.00 at q90–q50 | `results/jpeg_sweep.json` |
| Is post-compression "survival" real where it appears? | Mostly not — excess evasion on NPR is *negative*; compression itself is doing the work | `results/excess_evasion.json` |
| What transfers to a truly private detector? | Same recipe: 0.90. Different generator: 0.45. Different task: **0.00** | `results/transfer_canonical.json` |
| Is the wall the network architecture? | No — backbone-only transfer is 0.00 even with a shared ResNet-50 lineage; the wall is the **training recipe** | `results/npr_noclip_transfer.json` |
| Can you train through the JPEG wall? | No — even true STE chaining through the codec reaches joint coverage 0.00 after compression; visible-cost variants (LPIPS 0.27–0.32) buy only 0.13–0.25 | `results/ste_vs_bpda.json` |
| Does a camera-noise physics basis help? | Barely: NPR 0.23→0.55 with the pure basis, nothing anywhere else — honest negative | `results/physnoise_pure.json` |

## Why this repository exists

The AI-detection literature measures a pipeline that does not exist. Detectors are
benchmarked on uncompressed images that platforms never serve; evasion papers report
victories over representations no user can upload. This study measures the pipeline
that does exist:

```
generate → perturb → upload → platform recompression → detector verdict
```

and the answer rearranges most of the furniture. Attackers and defenders turn out
to be fighting over the wrong variable. The two variables that decide real outcomes are operational:
what the attacker knows about the training recipe, and what the platform does to
the image on the way in.

## What we found, honestly stated

1. **Public detection is white-box detection.** Downloadable weights are surrogate
   weights. Cover the public architecture families and you've covered the public
   ecosystem. The one public detector whose family we couldn't cover — a SigLIP2
   model — is the one that survived. Draw your own conclusions.
2. **Imperceptibility is cheap.** An adaptive per-image budget controller finds
   evasion at median 3/255, and it isn't a LPIPS trick — independent metrics agree
   (SSIM 0.99, PSNR 40 dB), and so do never-tuned disjoint images.
3. **Survival is the hard vertex.** No configuration we built — codec-aware training,
   low-frequency restriction, physics-basis parameterization — reaches invisible +
   universal + surviving. Whether that corner exists at all is the field's open
   question. Ours is a weak-attacker negative, not a theorem — we say so ourselves.
4. **Compression is double-edged.** Excess-evasion decomposition shows NPR's apparent
   post-compression survival is entirely compression's own collateral damage — the
   attack is counterproductive once quantization noise dominates.
5. **The transfer wall is the training recipe, not the architecture.** Controlled
   retraining experiments with McNemar paired statistics: shared backbone alone
   transfers at zero; shared task and generator family is most of the wall.

## The process is part of the product

Before release, this paper survived — barely — a panel of five adversarial expert
reviewers instructed to kill it. They found: a preprocessing artifact that
invalidated our transfer table, a hidden free pixel channel masquerading as a
physics basis, mathematically inert loss weights, a never-measured joint-coverage
headline, mixed LPIPS units in the key comparison, and more. Every finding was
verified and either fixed or disclosed. **[The full review log is published](docs/REVIEW_LOG.md)**
because adversarial self-review should be standard practice in security
measurement, honestly — and because several of the flaws generalize to how this
literature evaluates itself.

## Quickstart

```bash
pip install torch torchvision numpy pillow lpips transformers open-clip-torch scipy
# verify our derivations against the shipped artifacts (CPU, seconds)
python analysis/excess_evasion.py
python analysis/mcnemar.py
# then the full reproduction map: docs/REPRODUCE.md
```

Full reproduction map — every paper number → artifact → script — in
[docs/REPRODUCE.md](docs/REPRODUCE.md). Total cost ≈ 3–4 GPU-hours on a consumer
card. The entire study ran on a single RTX 3050.

## Repository layout

```
paper/          the paper (markdown + HTML), figures, references
docs/           REPRODUCE · REVIEW_LOG · LIMITATIONS · METHODOLOGY
experiments/    every experiment script, artifact-keyed
results/        every measurement as JSON — no number without an artifact
analysis/       derivations (excess evasion, McNemar, mechanism estimand)
```

## For defenders

1. Train on the transformation the platform will apply — it decides whether
   compression protects or destroys you.
2. Public weights are white-box weights. The only working detector that survived
   was one the attacker could not cover.
3. Protect the recipe, not the backbone: task definition, augmentation envelope,
   and above all the training corpus.
4. Emit scores, not verdicts — ranking often survives attacks that flip thresholds.

## Ethics

This repository exists because the attack already exists. Detectors are being
deployed as trust infrastructure; measuring what they actually withstand is the
prerequisite for honest deployment. Nothing here requires non-public assets, and
the strongest practical defenses we know are described in the same detail as the
attacks. See the paper's ethics section for the full argument.

## Citation

```bibtex
@misc{picktwo2026,
  title={Imperceptible, universal, or surviving: pick two},
  year={2026},
  note={Measurement study of adversarial evasion of AI-generated-image
        detectors under platform recompression},
  url={https://github.com/tanm-sys/compression-decides}
}
```

## License

MIT — see [LICENSE](LICENSE). Third-party detector weights remain under their
original licenses and are downloaded at runtime, not redistributed.
