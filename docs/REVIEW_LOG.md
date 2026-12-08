# The Review Log

This repository documents not just a measurement study but the adversarial
review process that shaped it. Before release, the paper was put through a
panel of five independent expert reviewers, each instructed to try to kill it.
Two delivered verdicts of "reject." They were right about most of what they
found, and the study is materially more honest because of it. We publish the
record because we think it should be normal practice, and because several of
the findings generalize beyond this paper to how detector-evasion research is
usually evaluated.

The panel, in the order their reports landed:

| seat | verdict | core contribution |
|---|---|---|
| Journal-fit reviewer | desk reject → repositioned | found our novelty claim false on its face |
| Devil's advocate | major | found the serialization measurement flaw |
| Methodology reviewer | **reject** | found Section 8's preprocessing artifact, joint coverage, LPIPS backbone mixing |
| Adversarial-ML reviewer | major/reject | found the detached JPEG-STE, inert loss weights, adversarial-training units bug |
| Forensics reviewer | accuracy corrections | found PRNU mismatch, mechanism contradiction, unverified training claim |

## What the reviewers found, and what we did

### "No published study reports recompression survival" was false

Our first draft claimed a literature vacuum. The journal-fit reviewer pointed
at our own reference list: Diao et al. evaluate JPEG qualities 30–100, Mavali
et al. test social-media degradation, ForgeryEraser reports robustness at
q50–100. **Fix:** the paper was repositioned. What we add is the survival-curve
*shape* (the wall begins between q100 and q95, not gradually), the
compression-versus-detector asymmetry, the perceptual floor, and the mechanism —
not the phenomenon.

### The measurement pipeline scored continuous tensors, not shippable artifacts

The devil's advocate noticed that our coverage evaluation scored float tensors
while saving 8-bit PNGs. At 2–4/255 perturbation budgets, quantization is a
first-order perturbation. The honest headline degraded: worst-case evasion of
the shipped artifact is 0.78, not ~1.0. **Fix:** disclosed as a first-class
result (Section 6.4); the JPEG sweep's q100 column is now explicitly the
bit-exact measurement.

### Section 8's transfer decomposition was a preprocessing artifact

The most damaging single finding. The transfer experiment crafted and scored
attacks through a bilinear squash resize that no detector in the paper actually
uses; the canonical detector pipeline center-crops. When the reviewer rescored
the same adversarial images through the canonical pipeline, measured transfer
collapsed. **Fix:** the experiment was rerun end-to-end with crafting *and*
scoring through the canonical pipeline (`experiments/transfer_canonical.py`),
and the section rewritten from the new numbers. The reviewer also noted, fairly,
that rescoring squash-crafted images is a weaker control than re-crafting; the
canonical experiment is the decisive one, and its results are what the paper
reports.

### The "JPEG-aware" attack never backpropagated through the codec

Compressed views were detached in the attack loop — technically identity-BPDA
with multi-quality views, not straight-through-estimator training. The codec
model additionally omits chroma subsampling and integer quantization tables.
**Fix:** disclosed in text; a bake-off comparing identity-BPDA against true
STE chaining was run (`results/ste_vs_bpda.json`) and is reported.

### All loss weights were mathematically inert

Per-term gradient normalization cancels any positive scalar weight:
normalize(λg) = normalize(g). Every term in the attack ensemble casts exactly
one vote, and hyperparameter claims about weights were meaningless. **Fix:**
disclosed; the CLIP-anchor ablation is now correctly described as a
presence/absence manipulation, and the anchor-only and anchor-free controls
were run (`results/npr_noclip_transfer.json`).

### Joint coverage was never measured — and was 0.70, not ~1.0

Every artifact reported marginal per-detector evasion; no per-image outcome
matrix existed. The reviewer scored the shipped artifacts across the pool:
28/40 images evade all eight detectors simultaneously. **Fix:** the headline
claim now carries this number.

### LPIPS backbones were mixed in the headline comparison

The pixel-space champion's cost was reported in LPIPS-VGG (0.031) and the
physics attack's in LPIPS-AlexNet (0.006). On the common AlexNet scale the
champion also measures 0.006. The "cheapest evasion we measured" claim was a
unit artifact. **Fix:** retracted; every LPIPS figure in the paper is now
labeled by backbone, and cross-row comparisons use a common scale.

### The adversarially trained defense had a units bug

ε=8/255 was applied in normalized coordinates — effectively 4/255 in pixel
space — with single-step FGSM training presented as Madry-style. Its clean
false-positive rate on real images is 20%. **Fix:** the defense takeaway is
narrowed to what the experiment supports; the full adaptive-evaluation battery
is listed as required future work rather than claimed.

### Zero-count language

"Exactly zero" and "completely immune" at n=40 are inconsistent with the
Clopper–Pearson upper bound of 0.089 the same data imply. **Fix:** zero
results are reported as 0/n with upper bounds throughout.

### NPR's post-compression survival is compression's own damage

The excess-evasion decomposition the paper defined but never computed shows
NPR's attacked evasion after compression is at or slightly *below* its
compression-only evasion — the attack contributes nothing (or less) once
quantization noise dominates. **Fix:** Section 7.3 rewritten around the
decomposition; it is now one of the paper's sharpest results.

### The mechanism claim needed a null control

"Alignment collapse" as the JPEG mechanism is only interesting if random noise
doesn't collapse the same way. It mostly does (cosine 0.17 after q85 versus the
attack's 0.33) — compression decorrelates any small signal. **Fix:** the null
control is now part of Section 7.4, and the claim is correctly hedged: the
attack retains significantly more alignment than random noise, and it is still
not enough.

### The camera-noise attack secretly had a free pixel channel

The "physics-basis" attack optimized 196,608 free per-pixel coefficients
jointly with the 8 physics coefficients — the exact opposite of the section's
low-dimensional framing. **Fix:** the factorial rerun with the pixel channel
off (`results/physnoise_pure.json`) reports what pure physics coefficients
actually achieve.

### The physics basis secretly had a free pixel channel — and the pure basis does little

The "low-dimensional physics attack" optimized 196,608 free per-pixel coefficients
alongside the 8 physics coefficients. The factorial rerun isolates the truth:
with the pixel channel off and fresh per-image noise synthesis, the pure basis
moves only NPR (0.23 → 0.55) — the detector that reads what the basis encodes —
and nothing anywhere else. Section 9 is now an honest negative result, which is
arguably more useful than the inflated version was.

### Forensic inaccuracies the domain expert caught

A forensics-focused pass found three more: our text described true PRNU
(per-pixel, white) while the implementation built a smooth gain-shading field;
Section 7.2's compression-damage mechanism used the erasure story that Section
7.4's own measurements refute; and we asserted an unverified claim about NPR's
training pipeline (the augmentation is disabled in the shipped code, but the
claim as written overreached what we had verified). All corrected, plus a
compressed-real control experiment added to separate correlation-masking from
out-of-distribution blocking artifacts.

## What this process is for

Nothing in this list is exotic. Every item is the kind of flaw that survives
casual self-review and dies under adversarial expert scrutiny. We ran five
reviewers because the first two kept finding fatal things. The marginal cost
of each review round was hours; the marginal value was the difference between
a paper that is wrong in four load-bearing places and one that is measurably
right about a smaller, truer set of claims. If you take one thing from this
repository, take the method: instrument your pipeline so your claims are
checkable, then pay someone hostile to check them.
