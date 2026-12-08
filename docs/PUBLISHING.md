# Publishing checklist (for the owner)

The repository is staged for public release. What remains is yours to do.

## 1. Create the GitHub repo

Repo name: `compression-decides`
searchable, memorable, and named for the central finding; the paper title
lives in the README either way.

```bash
cd compression-decides   # wherever you cloned/staged it
gh repo create compression-decides --public --source=. --push
```

Then update `README.md`'s citation block with the real URL and amend.

## 2. Topics (drives discovery — set them)

```
adversarial-machine-learning, ai-generated-images, deepfake-detection,
image-forensics, adversarial-examples, jpeg, security-research,
measurement-study, reproducibility
```

## 3. Social preview image

Settings → Social preview → use `paper/figures/fig_jpegsurvival.png` — it is
the paper's central result in one image. Consider adding the repository title
as overlay text; GitHub renders it at 1280×640.

## 4. Release hygiene you control

- GitHub Pro: you can enable branch protection; keep `main` force-push-free
  so the review log stays trustworthy.
- Pin an issue titled "Reproduction reports" — third-party reproductions are
  the strongest trending signal a research repo can earn.
- The CHANGELOG-worthy event stream matters more than launch-day stars:
  the repo is structured so each future experiment (proper STE attack,
  factorial transfer study) is a release.

## 5. If you write it up elsewhere

The honest-hooks that make this work shareable:
- "We attacked AI image detectors. Then we recompressed the images once."
- "5 adversarial AI reviewers tried to kill our paper. We published what they found."
- "The perturbation survives JPEG as energy but not as direction."

All three are true; all three are in the paper with numbers.

## 6. Do NOT

- Do not claim detector X is "broken" — several are baseline-weak already;
  the paper reports baselines beside every attack number for this reason.
- Do not submit to HN/Reddit the same hour you push — let the artifact
  (citation block, social preview, topics) settle first; broken first
  impressions cost more than they earn.
