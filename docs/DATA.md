# Data and artifact setup

The scripts in `experiments/` need three kinds of external inputs. None are
redistributed here (licenses and size); all are regenerable or downloadable.

## 1. Detector checkpoints (`bench/`)

The in-distribution detectors are trained by the included scripts:

```bash
python experiments/train_indist.py          # bench/indist_resnet50.pth
python experiments/train_indist_adv.py      # bench/indist_adv_resnet50.pth
python experiments/train_variant.py --help  # bench/indist2/indist3a/indist3b
```

Each takes roughly 15–25 minutes on a 4 GB GPU. Pipeline order matters:
`gen_disjoint.py` (fake corpus variants) must run before `train_variant.py`
for the indist3a/indist3b cells.

## 2. Third-party detector weights (`third_party/`)

```bash
git clone https://github.com/WisconsinImageGroup/CNNDetection third_party/CNNDetection
git clone https://github.com/chuangchuangtan/NPR-DeepfakeDetection third_party/NPR-DeepfakeDetection
git clone https://github.com/Yuheng-Li/UniversalFakeDetect third_party/UniversalFakeDetect
```

Then fetch each project's released weights per its own README
(CNNDetection `blur_jpg_prob0.5.pth`, NPR `NPR.pth`, UniversalFakeDetect
`fc_weights.pth`). The Hugging Face public models download automatically on
first use (~6 GB total). Pinning: the artifacts in `results/` were produced
against the model revisions live on 2026-12-06/07; HF cards are mutable, so
verify before trusting a reproduction — this is a known hazard we disclose
in the paper.

## 3. Image corpora (`data/`)

- `data/ai/` — regenerate with `experiments/gen_disjoint.py` (SD-Turbo; the
  script contains the prompt list and seeds, disjoint per split).
- `data/real/` — 120 JPEGs from picsum.photos, e.g.:
  `for i in $(seq 0 119); do curl -sL "https://picsum.photos/seed/$i/512/512" -o data/real/r_$i.jpg; done`
  These are of unknown compression history — a disclosed confound
  (docs/LIMITATIONS.md). A provenance-controlled corpus is welcome as a
  contribution.

## 4. Champion adversarial artifacts

`results/imperc_v1/adv/*.png` are needed by the mechanism analysis
(`mech_estimand.py`, `methodology_artifacts.py`, `jpeg_sweep.py`).
Regenerate with `coverage_eval.py --attack minnorm`, or re-derive them with
`stealth.py` at the champion configuration documented in the paper
(eps cap 12/255, 60 steps, shrink 0.88 / grow 1.12, thresh 0.4).

## Compute notes

Everything ran on a single RTX 3050 (4 GB). Scripts are GPU-first but the
`EVASION_DEVICE=cpu` environment variable is honored where the workload is
CPU-feasible (mechanism analysis, quality metrics). Attack crafting on CPU
is technically possible and practically miserable.
