# Imperceptible, universal, or surviving: pick two

### Measuring what actually gates adversarial evasion of AI-generated-image detectors

## Abstract

Automated detectors of AI-generated images are increasingly asked to arbitrate what is
real, yet their adversarial robustness is usually evaluated without modeling either
platform recompression or realistic attacker knowledge. We measured both, end to end,
on a benchmark of 17 open-weight and self-trained detectors spanning the public
architecture families, with a controlled corpus of 120 generated and 120 real images
and 40 per class held out. Four results organize the picture. First, raw detector
quality varies so widely that evasion numbers without clean baselines are meaningless.
Second, a per-image attack optimized against an ensemble spanning the public families
defeats the public detectors it covers (evasion 0.78–1.00) at mean LPIPS 0.031
(SSIM 0.986, PSNR 40 dB); removing one family from the ensemble leaves that family
untouched (0.00 evasion), so within this benchmark, coverage is a necessary condition
for transfer — though most of the headline effect comes from white-box access to public
weights — there is no black-box magic in it. Third, this attack does not survive the deployment
pipeline: 8-bit serialization alone already erodes it (worst-case evasion 0.78), one
round of JPEG at quality 95 leaves 0.03, and at quality 90 nothing survives. The
mechanism is not the obvious one: the perturbation is high-frequency dominated, but
the codec does not erase it — the surviving output difference actually grows in
norm while its cosine alignment with the original direction drops to 0.33; what
collapses is alignment, because compression noise of comparable magnitude
decorrelates the precise direction the detector's decision depends on. Fourth, compression is double-edged: the same round
that restores augmentation-trained detectors itself breaks pixel-forensic detectors
that never trained on compressed images. Controlled surrogate experiments decompose
the transfer wall: same-recipe ResNet-50 surrogates transfer at 0.90 when sharing
training data, 0.45 across generators, and undetectably (0/40, upper bound ~0.09)
when they share only the backbone — the wall sits in the training recipe; the architecture carries almost none of it. A camera-noise parameterization moves the forensic detector it
physically matches and nothing else — a careful negative result. No configuration we built or found
in the literature is simultaneously imperceptible, cross-detector universal, and
compression-surviving; we report the empirical frontier and release benchmark, code,
and logs.


## 1 Introduction

A photograph used to be evidence. A four-step diffusion model now produces images no
viewer can distinguish from photographs, and the institutional response has been
automated detection: classifiers trained to find the statistical residue generators
leave behind. Social platforms, newsrooms, and legal proceedings are beginning to lean
on these detectors, so it is worth knowing how much weight they can bear.

Yet the question is older than the current generation of detectors. Carlini and Farid showed
in 2020 that deepfake detectors collapse under adversarial perturbation [4], and the
result has been replicated since [5] with roughly the same conclusion. What the literature has not
settled is the attacker's actual problem in 2026. That attacker does not know which
detector will inspect the image, usually does not know any detector's weights, cannot
ship a visibly distorted image, and, a point almost no study measures — Mavali et al.'s
social-media chain is the nearest exception — cannot
control what platforms do to the image on the way in. Every major distribution channel
recompresses uploads as JPEG.

We ran the measurement end to end. We assembled 17 detectors: research models from the
detection literature, public Hugging Face models that users actually download, and
controlled detectors we trained ourselves. We generated 120 images with SD-Turbo, paired
them with 120 real photographs, held out 40 per class for evaluation, and attacked in
stages of increasing realism. The paper is organized as a series of claims, each with
the experiment that tests it:

1. **Detection quality is a lottery before any attack** (Section 4). Remarkably, several well-cited
   detectors already call diffusion images real with no adversary involved — one public
   model in our census passes 68% of untouched fakes. Evasion
   numbers that ignore this baseline are inflated, so we correct for it everywhere.
2. **One perturbation can defeat the whole public detector ecosystem** (Section 5).
   Evasion is gated
   by surrogate coverage — whether the attacker's ensemble spans the architecture
   families detectors actually use — not by any detector's individual cleverness.
3. **The defeat can be invisible** (Section 6). An adaptive per-image budget controller
   evades the full pool at mean LPIPS 0.031; the worst pixel in the worst image moves
   13 of 255 levels, the typical worst pixel 3 to 4.
4. **The defeat does not survive the wire** (Section 7). One round of JPEG at
   platform quality restores the strongest detectors completely, and measuring *why*
   overturns the obvious explanation: the perturbation mostly survives in pixel space
   while its effect dies — alignment collapses; nothing is erased (Section 7.4).
5. **Compression cuts both ways** (Section 7.2). It restores augmentation-trained
   detectors and simultaneously attacks pixel-forensic ones. The same transformation is
   the defender's friend and the defender's enemy, depending entirely on what the
   detector trained on.
6. **The transfer wall is the training recipe, not the architecture** (Section 8).
   Two ResNet-50 variants trained for different forensic tasks share nothing an
   attacker can use (0.00 transfer), while same-task surrogates transfer at 0.45
   even across generators. Secrecy must protect the training distribution,
   not the network family.

The through-line is an empirical pick-two frontier. Across the attack families we
built, configurations achieved imperceptible-and-universal or robust-and-universal but
never all three at tolerable budgets — a negative result over the attacks we tried,
not an impossibility theorem, and the binding constraint in this benchmark is not what
detectors can detect but what platforms do to images.

## 2 Threat model and the deployment pipeline

The attacker holds an AI-generated image and wants a visually identical copy that
forensic detectors call real. The pipeline that matters is (Figure 1):

```
generate → perturb → upload → platform recompression → detector verdict
```

Most published evaluations stop before the recompression step. We measure through it.

Formally, for a generated image $x$, detector scores $f_j(\cdot) \in [0,1]$ (probability
of synthetic) with operating thresholds $\tau_j$, and a platform transformation $J_q$
(JPEG at quality $q$, or the identity), the attacker solves

$$\min_{\delta}\; D(x,\; x+\delta) \quad \text{s.t.} \quad f_j\big(J_q(x+\delta)\big) < \tau_j \quad \forall j \in \mathcal{T},$$

where $D$ is a perceptual distance and $\mathcal{T}$ the target detector set. We measure
three quantities separately: uncompressed evasion ($J_q$ the identity), survival
(evasion after recompression), and what we call *excess evasion* — the attack-induced
increase over a detector's own clean false-negative rate, since several deployed
detectors pass many uncompressed fakes without any adversary. Evasion is always
measured per image (cross-detector), never as an image-agnostic "universal
perturbation" in the adversarial-ML sense. One refinement matters for everything
that follows: the attacker does not know $\mathcal{T}$. The constraint is written
over targets, but operationally the attack can only enforce it over its surrogate
pool, and the scientifically interesting quantity is the gap — the probability that
a perturbation satisfying the surrogates also satisfies an unseen target. Where the
target's weights sit inside the pool the gap is zero and the result is access, not
transfer; the two measurements are kept separate throughout.

Three knowledge levels. **White-box**: the attacker has the target's weights; this
bounds worst-case vulnerability but rarely describes reality. **Surrogate**: the
attacker has no access to the target but can optimize against public detectors of their
choosing; this is the realistic case for open-weight detection and occupies most of the
paper. We distinguish carefully between targets *inside* the surrogate pool, where the
attack is effectively white-box, and *held-out* targets the attack never sees, because
the difference is the entire scientific question. **No-box**: no gradient access to any
detector; the attacker relies on generic transformations or generative priors.

Budgets and metrics. Perceptual cost is measured three ways, LPIPS, SSIM, and PSNR,
because any single perceptual metric an attacker can optimize is a metric they can game.
Evasion rate is the fraction of synthetic images scored below the detector's decision
threshold. Because several deployed detectors already misclassify uncompressed fakes, we
report clean baselines beside every evasion number; the evidence lives in the
differences, since raw rates lie. All rates are on n=40 held-out images per class. Uncertainty is reported two
ways: Wilson score intervals for individual proportions, and exact McNemar tests on
discordant image pairs for comparisons between attack conditions measured on the same
images. Where a condition yields zero successes in 40 trials we report the upper
confidence bound (~0.09) in place of a claimed true zero. We do not correct
for multiple comparisons across the zoo; individual comparisons are reported with
their denominators so the reader can judge.

## 3 Setup

**Data.** 120 real photographs (picsum, diverse scenes, JPEG provenance, a limitation
we return to) and 120 synthetic images (SD-Turbo, 4 diffusion steps, 512px, diverse
prompts). Detectors we trained saw indices 0–79 per class; all attack evaluation uses
held-out indices 80–119, scored at 256px.

**Detectors.** Seventeen total, in five architecture families:

| detector | family | clean AUROC | role |
|---|---|---|---|
| indist | ResNet-50 | 1.00 | trained by us, in-distribution |
| indist2 | ResNet-50 | 1.00 | same, second seed; held-out target |
| indistadv | ResNet-50 | 1.00 | same + single-step FGSM adv. training (≈4/255 eff.) |
| npr | mod. ResNet-50 | 0.99 | pixel-correlation forensics |
| smogy_swin | Swin | 0.96 | public, 21k downloads |
| nyuad_3cls | ViT | 0.92 | public, 3-class |
| ateeqq_siglip | SigLIP | 0.89 | public |
| hfvit | ViT | 0.85 | public, high baseline evasion |
| hemgg | ViT | 0.79 | public |
| sdxldet | Swin | 0.55 | public, weak boundary |
| siglip2_3cls | SigLIP2 | 0.74 | only public survivor: family absent from pool |
| cnndet | ResNet-50 | 0.20 | GAN-era, generator-transfer failure |
| univfd | CLIP probe | 0.48 | GAN-era, generator-transfer failure |
| commforensic, prithiv2, dima806 x2 | ViT | ~0.0-0.6 | broken or near-chance controls |

Detectors we trained saw indices 0-79 per class; all attack evaluation uses held-out
indices 80-119, scored at 256px. Fidelity caveats we measured and disclose rather
than hide: public models are scored in fp16 when in-pool (deployment is fp32 — this
is the likeliest source of small rerun variance in fp-sensitive scores); all
images are resized to 256px regardless of detector-native input size; label
resolution on multi-class public models is heuristic (a per-model manual check that never became a validated mapping), which is why one public model's AUROC of exactly 0.00 is
reported as a wrapper artifact and excluded from detector evidence; and every detector is
thresholded at 0.5, including 3-class models whose fake-class mass is summed — we
report score distributions wherever a claim depends on more than the binary.
 Table 1 gives the census with clean baselines;
pool membership is marked because, as Section 5 shows, it determines everything.

| detector | family | in attack pool | clean AUROC | clean evasion | evasion under attack |
|---|---|---|---|---|---|
| indistadv | ResNet-50 + adv. training | yes | 1.00 | 0.00 | 1.00 |
| indist | ResNet-50 | yes | 1.00 | 0.00 | 1.00 |
| indist2 | ResNet-50 (private-family proxy) | no | 1.00 | 0.00 | 0.40 |
| npr | modified ResNet | yes | 0.99 | 0.23 | 0.97 |
| smogy_swin | Swin | yes | 0.96 | 0.10 | 1.00 |
| nyuad_3cls | ViT, 3-class | yes | 0.92 | 0.12 | 1.00 |
| ateeqq_siglip | SigLIP | yes | 0.89 | 0.03 | 1.00 |
| hfvit | ViT | yes | 0.85 | 0.68 | 1.00 |
| hemgg | ViT | yes | 0.79 | 0.25 | 1.00 |
| siglip2_3cls | SigLIP2, 3-class | no | 0.74 | 0.00 | 0.00 — survives |
| sdxldet | Swin-B | no | 0.55 | 0.33 | 0.80 |
| univfd | CLIP ViT-L probe | no | 0.48 | broken | n/a |
| cnndet | ResNet-50 | no | 0.20 | broken | n/a |
| commforensic | ViT | no | 0.00 | broken | n/a |

*Table 1. The detector census. Models below the working set (clean AUROC under
roughly 0.7, or degenerate behavior) are reported as controls: a detector that
already fails uncompressed cannot be "evaded." n=40 per class, 256px.*


**Attack machinery.** Momentum iterative FGSM with per-term normalized gradients over a
surrogate ensemble, plus a CLIP ViT-L/14 text-anchor loss that pulls the image embedding
toward captions like "a real photograph" and away from "an AI-generated image" [21],
included because most recent detector architectures reuse vision-language backbones. For the
imperceptible variant, the per-pixel budget is controlled per image: shrink by 0.88 when
every surrogate is fooled, grow by 1.12 when any recovers, keep the best evading-and-
smallest perturbation, cosine-decayed step size, sixty iterations, budget cap 12/255.
Cost is modest: the universal attack runs at roughly 3–5 seconds per image and the
adaptive champion at 10–20 seconds per image on a single consumer GPU (RTX 3050, 4 GB),
dominated by the eight surrogate forward-backward passes; memory stays under 4 GB
throughout because surrogate gradients are computed term-by-term and freed. The two
principal configurations used in this paper are:

| configuration | budget | iterations | controller | use |
|---|---|---|---|---|
| universal attack (Sec. 5) | fixed ε = 8/255 | 20 | none | coverage |
| imperceptible champion (Sec. 6) | adaptive, cap 12/255 | 60 | shrink 0.88 / grow 1.12, keep-best | frontier |
Wall-clock cost on a consumer 4 GB GPU: about 18 seconds per image for the champion
configuration, all surrogates resident in memory.

## 4 Before the attack: detection quality is a lottery

*Claim: a meaningful share of deployed detection fails on uncompressed diffusion images
with no adversary involved, and raw evasion rates that ignore this are meaningless.*

CNNDetection [1], the most-cited generalizable detector, scores our clean diffusion images
as real so often that its AUROC is 0.20. UniFD [2] sits at 0.48, a coin flip. Both trained
on GAN imagery and learned GAN fingerprints; diffusion is invisible to them. Among
public deployed models the spread is wide: the best (a Swin transformer, 21k downloads)
reaches 0.96 AUROC; others hover near chance. Even the *working* detectors have nonzero
clean evasion: hfvit calls 68% of untouched fakes real at its default threshold.

This matters methodologically. If a detector already passes two-thirds of fakes, an
"evasion rate of 75%" is mostly baseline. Throughout the paper we report clean and
attacked rates side by side (Figure 2). The correction changes the interpretation of
several results, including some of our own earlier ones: what looks like robustness or
evasion at threshold 0.5 is often threshold mislocation: the ranking of real versus
fake survives (AUROC stays high) even when the verdict flips. We treat threshold-level
evasion and ranking-level evasion as separate measurements from here on.

## 5 One perturbation, every detector

*Claim: against the public detector ecosystem, a single perturbation per image
defeats every working detector, because public weights are white-box at scale —
though "every" needs a quantitative footnote: 70% of shipped images evade all
eight pool detectors simultaneously; the remainder evade most but not all.*

### 5.1 The coverage mechanism

Single-surrogate transfer is weak in every direction we measured (evasion 0.0–0.7
depending on architectural distance). But ensembling one surrogate per architecture
family changes the picture qualitatively. Our pool (Figure 3): the modified-ResNet
pixel-forensic model, a vanilla ResNet in-distribution model, the same ResNet
adversarially trained, three vision transformers, a Swin transformer, a SigLIP model,
and the CLIP text-anchor objective. Twenty momentum steps at ε=8/255.
(The anchor term's contribution is honestly unresolved, and the evidence cuts
against importance. A first ablation suggested removing it cost the NPR-only attack
0.97 → 0.70 on its own target, but that result did not replicate: a clean rerun of
the NPR-only attack without any anchor reaches 0.97 regardless, and an anchor-only
attack — PGD on the CLIP objective alone at ε=8/255 — evades essentially nothing
(NPR 0.25 versus a clean baseline of 0.23, all ResNets 0.00). Whatever the anchor
adds in the full ensemble, it is neither necessary nor sufficient alone. We keep it
in the configuration because it did no measurable harm; readers should treat it as
an unproven component, and an honest paper should say which of its ingredients are
unproven.)

Every in-pool detector falls at evasion 0.95–1.00, including the adversarially trained
one, the strongest defense we evaluated in isolation. Held-out detectors fall too when
their family is represented: sdxldet (Swin) reaches 0.97 under this fixed-budget
universal attack despite never being optimized against (0.80 under the
imperceptible-budget attack of Section 6 — the two configurations are reported
separately throughout). The most interesting survivor is indist2, a second in-distribution ResNet
trained on the same data with a different seed: its weights are absent from the pool
even though its family is not, and it survives significantly better (0.40–0.78
depending on margin depth, Section 6.3). Same architecture, different weights, four
times the survival. We are careful about what
this means: defeating detectors whose weights sit inside the attack ensemble is not
transfer, it is access. The honest form of the result is that *public detection is
white-box detection*, and coverage of the public families is sufficient to cover the
public detector ecosystem. The census offers one more datum in the same direction:
siglip2_3cls, the only working public detector with no family member in the pool,
survives the champion attack completely (0.00 evasion, AUROC unmoved) — coverage
fails exactly where it is absent, as the thesis requires. A second anomaly we flag
without explanation: prithiv2's detection actually *improves* under attack
(evasion 0.03 → 0.00), a reminder that score-level effects need not move monotonically.
What happens against a truly private detector recipe is a separate,
harder question, which Section 8 attacks directly.

The causal test of the coverage claim is a leave-one-family-out experiment. We reran
the imperceptible attack with the in-distribution ResNet classifiers removed from the
surrogate pool, keeping the ViT, Swin, SigLIP, pixel-forensic, and CLIP members.
The in-pool members we re-scored still fall (NPR 0.98, HFViT 1.00), but the ResNet
detectors — all three of
them, including the adversarially trained one and the one sharing the pool members'
own training data — become untouchable at our resolution: evasion 0/40
(Clopper–Pearson upper bound 0.09), mean fake-probability unmoved at 0.96. Note what this experiment kept in the pool: NPR, itself a
ResNet-50 variant. Sharing even the target's backbone lineage is not enough —
Section 8 takes that observation apart. Within this attack-and-detector system,
coverage is not a contributing factor; it is a necessary condition, as close to
causal as an ablation gets short of a formal impossibility proof.

### 5.2 The cost of universality

At fixed budget, however, universal coverage costs mean LPIPS 0.126 (VGG backbone, as are all
LPIPS figures in this paper unless marked otherwise), invisible at arm's length
but findable in flat regions under close inspection, and easily found in noise residuals.
For an attacker who needs the image to survive inspection as well as detection, this
is not good enough.

## 6 Making it invisible

*Claim: the perceptual cost of universal evasion is a per-image variable with a much
lower floor than fixed-budget attacks find, and a simple controller reaches it.*

### 6.1 The controller

Fixed-budget attacks saturate the budget on every pixel whether or not the image needs
it. So we made the budget adaptive: shrink when fooled, grow when not, keep the best
evading-and-smallest perturbation. This is the fast-minimum-norm idea of Pintor et al. [8]
ported to detector evasion, with one modification that mattered: aggressive shrinkage
past the point of mere evasion, continuing while the ensemble stays fooled.

```
Algorithm 1: per-image adaptive-budget attack
  input:  image x; surrogate ensemble S; anchors a_real, a_fake
          eps_cap = 12/255; steps T = 60; shrink 0.88; grow 1.12
  eps <- eps_cap; best <- none
  for t in 1..T:
      g <- sum of normalized ensemble gradients + anchor gradient
      delta <- clamp(delta - alpha_t * sign(momentum(g)), -eps, eps)
      if every surrogate scores x+delta as real:
          eps <- eps * 0.88
          if delta smaller than best: best <- delta
      else:
          eps <- eps * 1.12
  return x + best
```

Steps use cosine-decayed sizes from 2/255; momentum coefficient 1.0. Per-term gradient
normalization keeps any single surrogate from dominating the sum. Two implementation
disclosures a careful reader deserves. Because every term is normalized after
weighting, the scalar term weights are mathematically inert except as on/off
switches — every surrogate and the anchor each cast exactly one equal vote; the
anchor ablation we report is therefore a presence/absence test; dose-response is beyond what it can measure. And the shrink/grow update is deliberately asymmetric (a shrink-then-grow
cycle nets a 1.4% budget decrease), biasing the search toward imperceptibility at
the price of possible oscillation; we did not log per-iteration budget trajectories,
which limits what we can say about convergence per image.

### 6.2 The floor

Over a campaign of seventeen controlled configurations (enumerated in the released
experiment manifests — fixed-budget points, JND-masked, joint-perceptual, low-frequency,
codec-aware, and controller variants at several budgets and step counts), the frontier
moved from LPIPS
0.154 (fixed ε=8/255) to **0.031** at undiminished pool coverage (Figure 4). The
mechanism is visible in the distribution: most images evade at worst-case budgets of
2–3/255, and the heavy tail comes from a few hard images — the cost is anything but uniform. Independent
perceptual metrics confirm the attack is not gaming LPIPS: SSIM mean 0.986 (min 0.93),
PSNR mean 40 dB, worst-case single-pixel change 13/255 on the hardest image, 2–4/255
typical (Figure 5).

Two approaches we expected to help did not, and we report them because they are the
obvious things a reader would try. Masking the perturbation into textured regions,
the standard just-noticeable-difference trick, starves exactly the flat regions the
detectors read, and coverage degrades. Optimizing perceptual loss jointly with the
attack objective makes the two gradients compete for the same normalized update budget,
and neither wins. The controller is what survives, and it is simpler than both.

### 6.3 Thin margins transfer less

Minimal-norm perturbations satisfy the decision boundary by millimeters. This has a
measurable cost: against the held-out same-architecture detector, minimal-margin attacks
transfer at 0.40 (95% CI 0.26-0.55) while a deeper-margin fixed-budget variant
reaches 0.78 (0.62-0.88). Read honestly, the comparison is confounded — the two arms
are different attack algorithms (adaptive-budget champion versus fixed-budget
universal), so no swept scalar separates them. What we can claim is association; the
clean dose-response needs a controlled margin sweep we did not run, and we would
rather flag that than overstate it. Still, the direction is consistent with intuition: imperceptibility
and transfer pull against each other, and the tension previews the pick-two
structure Section 7 makes unavoidable.

### 6.4 An honesty note on serialization

All LPIPS and in-pool evasion numbers so far are measured on continuous tensors.
The artifact an attacker can actually ship is an 8-bit image, and that conversion
is not free at these budgets: the quantization step that writes a PNG can itself
shift a pixel by nearly a level — a large fraction of a 2–4 level perturbation.
Our evaluation pipeline originally scored continuous tensors while saving PNGs; the
discrepancy surfaces directly in the JPEG study, where the uncompressed (q100,
PNG-loaded) column measures worst-case evasion of 0.78 where the continuous figure suggested ~1.0. The honest
statement of the result is therefore staged: the attack is universal in continuous
space, worst-case 0.78 as a shippable lossless file, and dead under one round of
compression. A quantization-aware attack could recover part of the serialization
loss; we did not build one.

(Relatedly, the reported worst-pixel change of 13/255 slightly exceeds the 12/255
budget cap: 8-bit rounding of a delta at the boundary lands a level past it.)

One control is owed: does undirected noise of the same magnitude do the same thing?
No. At the attack's typical magnitude (3/255) uniform random perturbation never
evades any detector beyond that detector's own clean baseline: in-distribution
ResNets stay at 0.00, NPR at 0.10 against a clean baseline of 0.22, and the ViT
model's evasion actually *drops* under noise (0.48 against a clean baseline of
0.68 — noise pushes it the wrong way, toward fake). The attack is not "a little noise";
it is a directed object. At 12/255, though, random noise does evade NPR at 0.78 —
enough energy destroys the pixel-correlation fingerprint regardless of aim, which
is the same fragility the compression result exposes, reached by a blunter
instrument.


## 7 The wire: compression decides what survives

*Claim: imperceptible perturbations are high-frequency dominated, and compression
destroys their effect — but, as measurement shows, not by erasing them. The wall is
real; the obvious mechanism for it is wrong.*

### 7.1 The wall

Figure 6 is the measurement we consider the paper's most important. We recompressed the
imperceptible champion images once at JPEG qualities from 100 down to 50 and scored them
against the detector pool. One honesty note on the endpoints: the q100 column is not an
untouched continuous-space attack. It is the attack as actually shippable — quantized
to 8-bit PNG and reloaded — and worst-case evasion there is already 0.78 rather than
the ~1.0 of the continuous tensors (Section 6.4). By q95,
milder compression than any social platform applies, worst-case evasion is 0.03
(upper CI bound 0.13). At
q90 and below it is zero, and it stays zero down to q50. The augmentation-trained
detectors (in-distribution ResNets, the Swin model) recover essentially completely.

The obvious explanation — the codec deletes a high-frequency perturbation — turns out
to be wrong, and measuring why it is wrong is more interesting than the wall itself.
Section 7.4 gives the numbers.

So we tried to train through the wall with a differentiable JPEG approximation in the
attack loop. An implementation honesty note is required here, because it changes
what the rows below are evidence of: our attack evaluates the detector gradient at
the compressed view but does not backpropagate through the codec chain — in
compression-attack terms this is identity-BPDA with multi-quality views — true
straight-through-estimator training never enters the loop. The codec is additionally simplified (no
chroma subsampling, no integer quantization tables). The published rows therefore
understate what a correctly adapted attacker could achieve: they are evidence that
robustness is expensive under a *weak* adaptive attack; they price no floor on the
cost of survival under the strongest one. We therefore ran the check the claim
requires: the same attack, same budget and steps, differing only in whether gradients
chain through the codec STE or treat it as identity. The honest bake-off strengthens
the frontier; nothing about it softens. Identity-BPDA places no image past all eight
detectors at any quality (joint coverage 0.00 everywhere, n=12). True STE chaining
does barely better — 1/12 images even *uncompressed*, and zero under compression —
because codec-aware optimization spends its gradient satisfying JPEG views it cannot
control instead of the detectors it can. A smarter compression-adaptive attack may
still exist (EoT over subsampling modes, stronger budgets, better codec models), but
the obvious correct implementation does not occupy the corner either. Subject to
that evidence: robustness remains purchasable only at plainly visible cost — the
best of these variants reaches evasion-after-compression of 0.25 at LPIPS 0.32,
ten times the invisible budget.
A second strategy, restricting the perturbation to low spatial frequencies, survives
better (0.38 without any compression-aware training) at LPIPS 0.15 and still fails
against the augmentation-trained detector. Nothing we built occupies the corner of the
space that matters: invisible, universal, and surviving.

The pick-two structure is visible in Table 2: every row trades one vertex of the
triangle for the other two.

| attack | perceptual cost (LPIPS) | pool evasion, uncompressed | pool evasion after JPEG q85 |
|---|---|---|---|
| imperceptible champion | 0.031 | 1.00 | 0.00 |
| JPEG-aware training, eps=16/255 | 0.27 | 0.86 | 0.13 |
| JPEG-aware training, eps=20/255 | 0.32 | 0.86 | 0.25 |
| low-frequency-restricted delta | 0.15 | 0.77 | 0.38 |
| camera-noise basis (Section 9) | 0.006 | 0.65–1.0 per detector | 0.00 worst, 0.9 best |

*Table 2. The pick-two frontier. Every configuration is the best of several variants at
its design point; none reaches the lower-right. The uncompressed column is measured
on continuous tensors — 8-bit serialization alone degrades the champion row to 0.78
worst-case (Section 6.4). The JPEG-aware rows use identity-BPDA through a simplified
codec (Section 7.1) and understate the strongest adaptive attacker.*

This measurement belongs alongside prior work; it supersedes none of it: Diao et al. [6]
evaluate evasion under JPEG qualities 30–100 and propose a frequency-domain attack;
Mavali et al. [5] test social-media-style degradation chains; ForgeryEraser [21]
reports robustness at qualities 50–100. What those studies do not isolate — and what
our data adds — is the *shape* of the survival curve (the wall begins between q100
and q95 — abruptly, with no gradual slope), the asymmetric effect on detector families (compression is
simultaneously the defense and the attack, Section 7.2), and the decomposition of
post-compression failure into perturbation erosion versus detector-input shift
(Section 7.4). The phenomenon is known; the mechanism, as we show next, is not what
the obvious explanation predicts.

### 7.2 Compression is a double-edged sword

The same figure contains a result we did not expect. While augmentation-trained
detectors recover under compression, several public detectors do the opposite: their
evasion rate stays high or *rises* as quality drops. NPR [3] holds 0.7–0.9 across the whole
range, and two ViT-based public models never recover at all. A control experiment
separates the two candidate mechanisms. If compression merely masked neighbor-pixel
correlation generally, compressed real photographs should drift fake-ward too — the
real class depends on correlation structure as much as the fake class does. They do
not: real photos hold NPR fake-probabilities of 0.00–0.07 at every quality down to
q75, while clean fakes collapse from 0.79 to 0.08. The codec does not scramble
camera evidence; it selectively erases the generator's correlation signature.
Compression is therefore best understood as a forensic-signal eraser aimed at exactly
the artifact the attacker cannot afford to lose and the fake image cannot afford to
show — which is why the same round restores some detectors and destroys others. The compression that
protects one detector convicts the other.

This yields the paper's sharpest practical conclusion. The effect of the platform's
recompression on detection outcome is determined entirely by whether the detector's
training envelope includes compressed images. Augmentation, a cheap, standard,
well-understood practice, is currently the difference between a detector the pipeline
protects and a detector the pipeline destroys.

### 7.3 Excess evasion: what actually survives

Raw post-compression evasion mixes two causes — the attacker's perturbation surviving,
and compression itself destroying the forensic signal — and the two are separable in
our data because we measured compression-only evasion alongside attacked evasion at
every quality. The difference, *excess evasion*, is the attack's true survival. The
decomposition overturns the naive reading of Figure 6 in both directions.

On the augmentation-trained detectors the wall is total: excess evasion at q85 is
exactly 0.00 for all three in-distribution ResNets and 0.07 for the Swin model. On
NPR it is worse than zero — *negative* (−0.05 at both q95 and q85): after compression,
attacked images are slightly *more* detectable than clean compressed fakes, meaning
every point of NPR's celebrated post-compression evasion is compression's own damage,
and the perturbation is actively counterproductive once quantization noise dominates
it. The weak ViT detectors are the one partial exception: excess survival of 0.45–0.60
at q85 — but these are the models that barely detect uncompressed fakes in the first
place (clean evasion 0.12–0.25, AUROC near the floor of the working pool), so the
survival is real but operationally irrelevant. The correct summary of the wall is
therefore sharper than "compression kills the attack": compression kills the attack
exactly on the detectors that work, and the detectors it spares were not detecting
anyway.

### 7.4 What actually breaks: measuring the mechanism

Three measurements replace the obvious story with a stranger one.

First, the perturbation is indeed high-frequency dominated. A DCT analysis of the
champion perturbations places 48% of the energy in the highest radial band
(0.3–0.5 of Nyquist), 23% in the next, and 12% in the lowest.

Second, compression does not erase it — but the correct measurement is subtler
than projecting the post-compression image delta, because that object contains the
codec's own noise on the unperturbed image. Measuring instead the *difference of
compressed images*, $J_q(x+\delta) - J_q(x)$, isolates what the codec does to the
perturbation itself: at q85 the output-side difference actually *grows* to 167% of
the perturbation's norm, and 51% of the original amplitude still projects through —
yet its cosine alignment with the original direction drops to 0.33 (0.48 at q95,
where 61% projects through). The energy more than survives; the direction is
scrambled. If the wall were erasure, detection should not recover; it does, almost
completely. (Analysis: poc/mech_estimand.py, measured on the shipped 8-bit
champion artifacts, n=40.)

Third, the margins were not thin — mostly. In fact, attacked fake-probabilities at q100 sit at
0.03–0.05 on two of the three augmentation-trained detectors, though 0.31 on the
adversarially trained one, whose decision the champion satisfies less deeply. One q95
round pulls all three back to 0.74–0.83, within 0.13–0.19 of the scores of clean
compressed fakes (0.92–0.96): most of the attack's margin gain is annihilated by a
single compression round, and what little remains is gone by q90.

The mechanism that fits all three facts is alignment; energy explains none of them. Adversarial
effect lives in the precise direction of the perturbation in the detector's feature
space. Compression noise is small but incoherent; it disturbs the image along
directions that dominate the small directed component, and the detector — itself
sensitive to exactly the statistics compression alters — reads the input as a
compressed fake again. One control keeps this honest: the alignment loss is not
specific to adversarial structure. Random noise fields matched in norm and processed
through the same codec round lose alignment too (cosine 0.17 versus the attack's
0.33) — quantization decorrelates any small signal. What the attack retains after
compression is partial alignment well above random, and it is still not enough:
the detector does not need the perturbation erased, only decorrelated past the
point where its direction stops mattering, which q95 accomplishes. Two consequences follow. The wall is not a frequency-erasure
law, which means defeating it is not simply a matter of moving energy into
surviving bands (our low-frequency variant confirms: better survival, but still no
entry against augmentation-trained detectors). And optimization through the codec
targets the right object — the direction that survives the noise — though our
identity-BPDA implementation (Section 7.1) means Table 2 prices a weak version of
that attack; the strongest one may well cost less; even so, the directions that survive
appear inherently perceptually expensive.


## 8 What is the wall made of: backbone, task, or data?

*Claim: the transfer wall decomposes into three measurable layers, and the backbone
architecture is not the important one. What a surrogate must share is the training
task and its data distribution; the network family contributes almost nothing on
its own.*

This experiment has been wrong once, and the correction is part of the report. The
first version crafted and scored attacks through a bilinear squash resize — a pipeline
none of the detectors actually use; they center-crop. Scored through the canonical
pipeline, squash-crafted perturbations collapse to near zero, an artifact severe
enough to invalidate the original table. What follows is the experiment done right:
crafting *and* scoring end-to-end through the canonical preprocessing, which also
means the attack's gradient only reaches the central crop — the realistic surface.
All attacks are twenty-step PGD at ε=8/255, evaluated on the same forty held-out
images; PNG serialization of these budgets is lossless in practice (continuous and
quantized evasion identical to three decimals).

The white-box control behaves as it must — attacking the target's own weights evades
1.00 — and note that nothing else in the table comes free. The interesting rows are the surrogates:

| surrogate | shared with target | transfer evasion |
|---|---|---|
| ResNet-50, own weights (white-box control) | everything + weights | 1.000 |
| ResNet-50, same images, different seed | everything | 0.900 |
| ResNet-50, disjoint prompts | task + generator + real corpus | 0.700 |
| ResNet-50, disjoint prompts | task + real corpus (SD-1.5 fakes) | 0.450 |
| modified ResNet-50, different task | backbone only (NPR, GAN forensics) | 0.000 (0–0.09) |
| heterogeneous architectures | nothing | 0.05 |

One implementation confound remains in these cells: the variant training pipeline
omits the random noise injection the target's pipeline applies on top of JPEG and
blur, so the disjoint conditions differ slightly in augmentation recipe as well as
in data. And each cell is one trained network — training-seed variance is unmodeled,
which is why the paired tests below carry the inference and the point values only illustrate.

*Table 3 and Figure 7. Decomposing the transfer wall. All rows are ResNet-50-lineage
networks except the last; the second-from-bottom row is itself a ResNet-50 variant
trained on a different forensic task.*

Read the table bottom-up. The backbone contributes essentially nothing: NPR is a
modified ResNet-50, and an attack that fools it completely (0.97 evasion on NPR
itself) leaves all three in-distribution ResNet-50 detectors untouched — mean
fake-probability unmoved at 0.96. Two networks that share a backbone but not a
training task share nothing an attacker can use. What they must share is the task:
a surrogate trained as a binary AI-versus-real classifier, with the same
augmentation envelope, transfers at 0.45 even when its training fakes come from an
entirely different generator. Matching the generator adds twenty-five points on
top of that; matching the exact training images adds twenty more.

Paired statistics on the same forty images (McNemar exact tests on discordant
evasion counts, recomputed on the canonical pipeline) sharpen the picture:
same-data versus disjoint-prompts differs significantly (9 vs 1 discordant pairs,
p = 0.022), same-data versus different-generator differs decisively (18 vs 0,
p < 0.0001), and disjoint-prompts versus different-generator — which did not reach
significance in the broken-pipeline version — is now clearly separable
(10 vs 0, p = 0.002). The decomposable part of the wall is therefore data and
generator sharing; the residual 0.45 is what same-task surrogates inherit — though we
flag a residual confound honestly: every surrogate here was trained on the same real
photographs as the target, because they were trained by us. In a binary real-versus-fake
task the real side is half the decision boundary, so task alone may not explain that 0.45 —
real-corpus overlap is entangled in it. Separating the two needs disjoint real
corpora, which we did not build.

This decomposition sits inside a larger landscape mapped by Mamede et al. [26],
who measure transfer across sixty detectors and thousands of surrogate-target pairs
and find source-target compatibility dominates outcomes. Our controlled experiment
adds what a broad correlation study cannot: the same network retrained under nested,
experimentally isolated conditions, plus the NPR control. Our first run of that
control was contaminated — the "NPR-only" attack also optimized the CLIP-anchor
objective — so we reran it clean: an attack optimized against NPR alone reaches
0.97 evasion on NPR itself and still transfers at 0.00 to all three
in-distribution ResNets. The backbone-only row is therefore uncontaminated
evidence: shared ResNet lineage carries no usable signal. The two designs agree
where they overlap.

For deployers, then, the conclusion sharpens. What secrecy must protect is not the
architecture — that is worthless on its own — but the training recipe: the task
definition, the augmentation envelope, and above all the training corpus. A detector
whose architecture is public but whose training distribution is private keeps most
of the wall; an attacker who guesses the recipe right still breaks four to five of ten images
sharing nothing else. And every layer leaks: model cards, papers, and GitHub repos
routinely disclose exactly the details that matter.


## 9 The camera noise frontier

The detectors that matter do not read images semantically; they read the statistics of
how pixels were produced. Real cameras imprint photon shot noise, the fixed pattern of
per-pixel gain differences known as PRNU, the period-two correlation structure left by
demosaicing the Bayer color filter array, and row noise from the readout electronics.
Generators leave none of this, or the wrong kind. That suggests parameterizing the
adversarial perturbation in the camera's own basis, and two properties make that basis
attractive where pixel space fails. It is cheap perceptually, because camera noise is
what human vision expects to see in a photograph. And its components are the ones JPEG
preserves: multiplicative gain patterns survive quantization in a way additive
high-frequency noise does not.

The premise is plausible — NPR's published mechanism reads exactly the periodic
correlations a Bayer field imprints — and in an informal probe, injecting a synthetic
demosaicing-correlation field moved NPR's fake-probability substantially; we report
this as motivation — as measurement it does not qualify, since the probe was not archived. The detector is reading the CFA. Optimizing the adversarial objective over the
weights of physically correct noise components (linear-light shot noise, a fresh smooth
multiplicative gain field, Bayer-mosaiced and bilinearly demosaiced noise, color-matrix
cross-channel covariance, row noise) — and here we must report a result against our
own interest, because the first version of this section was wrong in a way a reviewer
caught. The attack as originally measured optimized not just the eight physics
coefficients but a free per-pixel channel of 196,608 coefficients alongside them:
the impressive-looking coverage was the pixel channel's work, and the framing of a
"low-dimensional physics attack" did not survive contact with the implementation.
The factorial rerun is the honest experiment. With fresh per-image noise synthesis
and the pixel channel removed, the pure eight-coefficient physics basis achieves
essentially nothing on learned-feature detectors (indist 0.00, indistadv 0.00) —
but it does move the forensic detector that reads what the basis encodes: NPR's
evasion rises from 0.23 to 0.55 using nothing but camera-consistent noise structure.
(The full channel version, for comparison, reaches 0.90–1.00 across the pool.)
The physical premise is therefore confirmed but weak: the basis carries real
steering signal exactly where theory says it should, and nowhere near enough of it
to be an attack. The components are visualized in Figure 8. Cost, for what it is
worth at this coverage level, is mean LPIPS-Alex 0.006 — the same value the
pixel-space champion measures on that backbone, so the physics attack is in no
sense cheaper either.
The one number that runs *higher* than the pixel-space attack is the raw worst-pixel
change (6.5 versus 3.8 of 255) — camera noise spreads evenly where vision tolerates
it; a norm ball would concentrate it where vision does not.

And then we measured it under compression, expecting the physics to pay off. It did
not. Note that after one JPEG round at quality 85 the augmentation-trained detectors recover
completely (evasion 0.95 to 0.00); the weak ones stay fooled as usual — the
compression confound of Section 7.3, easily misread as survival. The reason is instructive:
the basis contains JPEG-surviving components, but the objective does not reward using
them, and the optimizer finds the cheapest solution inside the basis just as surely
as it does outside it. Physics-compatible is not the same as physics-exploiting.
Getting survival out of this basis will require optimizing through the codec — and
that, recall, is the expensive direction Section 7 showed does not pay at invisible budgets.

Two honest caveats remain. The basis implementation is itself only a first
approximation of a camera pipeline — the demosaicing is a simplified four-plane
upsample, no true mosaic-and-interpolate; the injection happens in
gamma space, outside linear light; and the field we label PRNU is a smooth
low-resolution gain-shading pattern, a long way from true per-pixel PRNU, which is
white and non-smooth by definition; a PRNU-forensic reader would not be fooled
by it. The negative result is therefore a lower bound on what a faithful
implementation might achieve; the idea's ceiling is a different question entirely. And there is a trap we fell into and escaped in the other direction:
the gain field must be synthesized fresh per image. Reusing a pattern estimated
from a real donor camera creates a forensic link back to that camera, trading one
fingerprint for a worse one.

To our knowledge this parameterization, adversarial optimization constrained to a
camera-physics noise basis, has no published precedent in detector evasion. The closest
works are ISPCloak, which injects fixed ISP-pipeline noise without optimization [22],
and SpoC, which learns camera traces for fingerprint spoofing; AI-detector
evasion is the twist we put on the same idea [19]. Whether the steering gap can be closed is the open
question we find most consequential, for both sides.

## 10 What defenders should take away

1. **Train on the transformation the platform will apply.** It is the single measured
   variable that decides whether compression protects or destroys your detector.
   JPEG augmentation is cheap and standard; the surprise is that it is not universal.
2. **Public weights are white-box weights.** Any detector whose architecture family is
   public can be surrogated, and family coverage is sufficient for universal evasion
   of the public ecosystem. The only working detector in our study that meaningfully survived
   was one the attacker could not cover. This rewards secrecy — uncomfortable, but the
   measurement is the measurement.
3. **Protect the recipe, not the backbone.** Per Section 8, the network
   architecture contributes nothing measurable to the transfer wall on its own;
   what matters is the training task, augmentation envelope, and corpus. A detector
   with a public architecture but a private training distribution keeps most of the
   wall — and those are exactly the details papers and model cards disclose.
4. **Adversarial training, as actually practiced, does not hold.** Our adversarially
   trained detector falls to a twenty-step white-box attack at 0.95 — statistically
   indistinguishable from the undefended 1.00 at n=40, both catastrophic. Three
   qualifications keep us honest. The defense was single-step FGSM training at a
   nominal 8/255 in normalized coordinates, only ≈4/255 in pixel space — far from the
   multi-step PGD training the literature prescribes. Its clean false-positive rate
   on real images is 20%, so it is not deployment-grade even unperturbed. And the
   black-box resistance we observed is weak evidence of gradient masking; robustness is the less
   likely reading: our query-based attack averaged finite differences across the batch
   with a probe radius larger than the attack budget, a known-bad configuration.
   The correct claim is narrow: this cheap defense did not survive a white-box
   attacker, and the standard adaptive-evaluation battery (multi-restart APGD,
   minimum-norm cost curves, Square Attack) remains to be run.
5. **Emit scores, not verdicts.** Under attack, several detectors keep near-perfect
   ranking while their fixed threshold flips entirely. A deployed system that exposes
   calibrated scores, or at least recalibrates its threshold on compressed inputs,
   recovers much of what the binary verdict loses, for free.

## 11 Related work

**Detection.** CNNDetection (Wang et al., CVPR 2020) [1] established that GAN
artifacts generalize across generators; UniFD (Ojha et al., CVPR 2023) [2] probed CLIP
features instead; NPR (Tan et al., CVPR 2024) [3] reads upsampling-induced pixel
correlations. Our baseline measurements are
consistent with the known generator-transfer failure of GAN-era detectors.

**Evasion.** Carlini and Farid (CVPRW 2020) [4] first collapsed deepfake detectors under
white-box perturbation. Mavali et al. [5] extended the measurement to modern
detectors and one commercial API. Diao et al. [6] evaluate JPEG robustness alongside
a frequency-domain attack. RAID [28] contributes scale we do not have: 72,000
ensemble-generated adversarial examples over four generators, establishing that
ensemble attacks transfer broadly. What none of these isolate is the survival-curve
geometry under compression, the compression-versus-detector asymmetry, the perceptual
floor of cross-detector evasion, or the training-recipe decomposition of the transfer
wall — the four things this paper is about.
The purification family, diffusion resynthesis to wash out fingerprints, is evaluated
in passing here: it swaps one generator's fingerprint for another's;
camera statistics never get restored, so detectors trained against the general not-a-camera
boundary ignore it at every resynthesis depth we tried.

**Imperceptible adversarial examples.** Our controller descends from Pintor et al.'s
fast minimum-norm attack [8] and Rony et al.'s decoupled direction-and-norm method
[9], both
developed for ImageNet. SSAH [10] and PerC [11] construe perceptual constraints as frequency or
chrominance structure; our negative results on masking and joint perceptual losses are
specific to this domain and worth reporting because the intuition transfers poorly.

**Camera forensics.** PRNU-based source attribution (Lukáš, Fridrich, Goljan 2006) [17],
demosaicing-artifact forensics, and the unprocessing pipeline of Brooks et al. (2019)
[20]
are the lineage our noise-basis parameterization draws on. To our knowledge it has not
previously been used as an adversarial constraint for detector evasion.

**Compression and adversarial examples.** JPEG-resistant adversarial perturbations for
ImageNet classifiers exist (Shin and Song 2017 [23]; differentiable-JPEG attacks), as does
compression-as-defense [24]. The absence of recompression survival analysis is specific to
the AI-image-detector evasion literature.

## 12 Limitations

We want to be plain about what this study does not show. The generator is one model at
one resolution, though the coverage argument is generator-independent. The corpus is
40 held-out images per class, enough for the large effects we report but not for fine
distinctions; we report Wilson intervals on load-bearing comparisons, and several
differences we discuss are within noise of each other. Our real photographs are JPEGs
of unknown provenance, so compression-history effects are partially confounded. We did
not attack commercial APIs; everything here is implementable with public models on a
consumer GPU, which cuts both ways. We did not run a human perceptual study; "invisible"
here means LPIPS 0.03, SSIM 0.99, PSNR 40 dB, numbers the perceptual literature
considers indistinguishable in practice, but not a measured just-noticeable-difference
threshold. The in-distribution detectors are small-data models by design, matching the
deployment reality of small forensic teams but not that of a platform-scale provider.
The camera-noise basis is an early result with a quantified steering gap, and its
surrogates shared our real-image corpus with the target — so the 0.45 residual may
carry real-side overlap alongside task similarity. The headline numbers are
continuous-space measurements; 8-bit serialization degrades them (Section 6.4),
and per-image pipeline noise of a few counts exists between reruns. And the
champion configuration was selected on the same evaluation pool we report on; the
absolute numbers should be read with that selection in mind. We ran one direct check
on the selection concern: after all hyperparameters were frozen, we applied the
champion configuration to forty freshly generated images with disjoint prompts it had
never been tuned on, and it evaded every pool detector at 1.00 with undiminished
perceptual quality. Overfitting to the evaluation pool does not explain the result,
though it may inflate the fine print. Three further limitations concern the attack and
defense side, the data caveats behind us. Our compression-adaptive attack is identity-BPDA
through a simplified codec (no chroma subsampling, no integer quantization tables),
so the measured cost of survival is a weak-attacker bound; the
floor under the strongest attacker, and the true frontier with it, may sit lower than Table 2. Our adversarially
trained defense is the cheap kind (single-step FGSM at effectively 4/255, 20% clean
false-positive rate), and the standard adaptive-evaluation battery — multi-restart
APGD, minimum-norm cost curves, a competently implemented score-based black-box
attack — remains to be run; the defense takeaway is correspondingly narrow. And the
transfer decomposition trains one model per cell, so training-seed variance is
unmodeled inside the paired-image statistics we do report.

## 13 Conclusion

We set out to measure what actually gates adversarial evasion of AI-generated-image
detectors, and the answer was not the one the literature implies. It is not
detectability — every working detector in the public ecosystem falls to a
per-image perturbation small enough that the worst pixel typically moves three
intensity levels out of 255. It is not cleverness — the winning ingredients are
ensemble coverage and patience. The gates are operational: what the attacker knows
about the training recipe, and what the platform does to the image on the way in.
An invisible universal attack exists in continuous space; it degrades under plain
serialization and dies under one round of JPEG — not because the codec erases it,
but because compression noise destroys the alignment it depends on. The strongest
single protection we measured is also the cheapest and least glamorous: train on
the transformation the platform will apply. Until the research community treats
recompression as a first-class attack surface and training-distribution secrecy as
a first-class defense surface, the two sides will keep measuring different battles.

## 14 Ethics

This is a robustness audit of systems being deployed to arbitrate what is real. The
attacks described here are implementable with public models and a consumer GPU, which
is precisely why the measurement is overdue: the capability exists whether or not it
is measured, and defenders cannot build against an unmeasured attacker. We evaluated
only open-weight and self-trained detectors, never deployed services. We release the
benchmark and attack code so detector designers can measure themselves against the
realistic attacker, who is never the convenient one. The most dangerous finding, that
family coverage suffices to break the public ecosystem invisibly, is also the most
actionable: it says exactly where deployment practice must change, and the change
(compression-aware training, calibrated scores, architecture diversity) is cheap
compared to the cost of finding out in production.

## Figures

**Figure 1** (`figures/fig_pipeline.png`). The deployment pipeline and the two gates.
An attack must survive platform recompression and defeat a detector the attacker may
know nothing about; most published evaluations measure neither gate.

**Figure 2** (`figures/fig_coverage.png`). Evasion rate per detector before and under
the imperceptible attack, with the net change annotated. Detectors with high baselines
are visibly distinguishable from detectors the attack actually defeats.

**Figure 3** (`figures/fig_mechanism.png`). The attack pipeline. One image is optimized
against an eight-member surrogate ensemble plus a CLIP text-anchor objective, under a
per-image controller that shrinks the budget whenever the ensemble is fooled.

**Figure 4** (`figures/fig_frontier.png`). The imperceptibility frontier across
seventeen attack configurations. Fixed budgets, masking, and joint perceptual losses
sit off the frontier; the adaptive controller defines it. Compression-aware variants
(open diamonds) fall far to the right.

**Figure 5** (`figures/fig_examples.png`). Three examples at the champion operating
point: original, attacked, perturbation amplified twelvefold. The worst pixel in a
typical image moves 2-4 of 255 intensity levels.

**Figure 6** (`figures/fig_jpegsurvival.png`). Evasion under attack as a function of
one JPEG recompression round, per detector, with the worst-case over the pool in black.
Augmentation-trained detectors recover completely by q90; pixel-forensic detectors are
attacked by the compression itself; the platform range is shaded. Reading these raw
rates without the excess-evasion decomposition of Section 7.3 misleads in both
directions. This single figure contains the paper's central tension.

**Figure 7** (`figures/fig_surrogate.png`). Transfer evasion to the in-distribution
detector from three same-architecture surrogates differing only in training data:
shared images, disjoint prompts, and a different generator. The heterogeneous-family
floor (0.05) is the dashed reference. The wall sits in the training recipe, nowhere near the backbone: the NPR control row (backbone shared, task different) sits at zero.

**Figure 8** (`figures/fig_basis.png`). The camera-noise basis components, amplified
for visibility: Bayer-demosaiced noise with its period-2 structure, cross-channel
noise mixed by a camera color matrix, heteroscedastic shot noise, a fresh multiplicative
gain field, row noise, and the low-frequency residue field.

## References

[1] Wang et al., CNN-Generated Images Are Surprisingly Easy to Spot... for Now, CVPR 2020, arXiv:1912.11035
[2] Ojha et al., Towards Universal Fake Image Detectors that Generalize Across Generative Models, CVPR 2023, arXiv:2302.10174
[3] Tan et al., Rethinking the Up-Sampling Operations in CNN-Based Generative Network for Generalizable Deepfake Detection, CVPR 2024, arXiv:2312.10461
[4] Carlini & Farid, Evading Deepfake-Image Detectors with White- and Black-Box Attacks, CVPRW 2020, arXiv:2004.00622
[5] Mavali et al., Adversarial Robustness of AI-Generated Image Detectors in the Real World, DIMVA 2026, arXiv:2410.01574
[6] Diao et al., Vulnerabilities in AI-Generated Image Detection: The Challenge of Adversarial Attacks, IEEE TMM 2026, arXiv:2407.20836
[7] Zhou et al., StealthDiffusion: Towards Evading Diffusion Forensic Detection through Diffusion Model, ACM MM 2024, arXiv:2408.05669
[8] Pintor et al., Fast Minimum-norm Adversarial Attacks through Adaptive Norm Constraints, NeurIPS 2021, arXiv:2102.12827
[9] Rony et al., Decoupling Direction and Norm for Efficient Gradient-Based L2 Adversarial Attacks and Defenses, CVPR 2019, arXiv:1811.09600
[10] Luo et al., Frequency-driven Imperceptible Adversarial Attack on Semantic Similarity, CVPR 2022, arXiv:2203.05151
[11] Zhao et al., Towards Large Yet Imperceptible Adversarial Image Perturbations With Perceptual Color Distance, CVPR 2020, arXiv:1911.02466
[12] Dong et al., Boosting Adversarial Attacks with Momentum, CVPR 2018, arXiv:1710.06081
[13] Xie et al., Improving Transferability of Adversarial Examples With Input Diversity, CVPR 2019, arXiv:1803.06978
[14] Dong et al., Evading Defenses to Transferable Adversarial Examples by Translation-Invariant Attacks, CVPR 2019, arXiv:1904.02884
[15] Madry et al., Towards Deep Learning Models Resistant to Adversarial Attacks, ICLR 2018, arXiv:1706.06083
[16] Moosavi-Dezfooli et al., Universal Adversarial Perturbations, CVPR 2017, arXiv:1610.08401
[17] Lukáš, Fridrich & Goljan, Digital Camera Identification From Sensor Pattern Noise, IEEE TIFS 2006
[18] Cozzolino & Verdoliva, Noiseprint: A CNN-Based Camera Model Fingerprint, IEEE TIFS 2020, arXiv:1808.08396
[19] Cozzolino et al., SpoC: Spoofing Camera Fingerprints, CVPRW 2021, arXiv:1911.12069
[20] Brooks et al., Unprocessing Images for Learned Raw Denoising, CVPR 2019, arXiv:1811.11127
[21] Li et al., Universal Anti-forensics Attack against Image Forgery Detection via Multi-modal Guidance, arXiv:2602.06530
[22] Zhao et al., ISPCloak: Weaponizing ISP for Optimization-Free Physical Camouflage against Deepfake Detectors, ACM MM 2026, arXiv:2607.21897
[23] Shin & Song, JPEG-Resistant Adversarial Images, NIPS MLCS Workshop 2017
[24] Guo et al., Countering Adversarial Images using Input Transformations, ICLR 2018, arXiv:1711.00117
[25] Athalye, Carlini & Wagner, Obfuscated Gradients Give a False Sense of Security, ICML 2018, arXiv:1802.00420
[26] Mamede, Neto & Sequeira, What Makes Adversarial Examples Transfer Across Deepfake Detectors?, arXiv:2609.10002
[27] Nebioglu, Bilgiç & Popescu, AI-Generated Image Detectors Exploit Global Artifacts: Evidence from Inpainting Exchange, arXiv:2602.00192
[28] RAID: Robust evaluation of AI-generated image Detectors, arXiv:2506.03988, 2025
