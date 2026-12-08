# Pinned model revisions

The artifacts in `results/` were produced against these exact Hugging Face
revisions (snapshot commit hashes as cached 2026-12-06/07). HF model cards are
mutable — weights can be updated in place — so reproducibility depends on
pinning. Pass `revision="<hash>"` to the relevant loader or
`huggingface_hub.snapshot_download(repo_id, revision=...)`.

| model | revision |
|---|---|
| umm-maybe/AI-image-detector | 2d342e5ebb6296e1a1d5ef574e5fb252c933c042 |
| Organika/sdxl-detector | b37fede8562cb72b89ec201c0987f96ba21b518a |
| openai/clip-vit-large-patch14 | 32bd64288804d66eefd0ccbe215aa642df71cc41 |
| Smogy/SMOGY-Ai-images-detector | fb9aadb85642d707f05b40191689d60f75b9a3e6 |
| NYUAD-ComNets/NYUAD_AI-generated_images_detector | b0a2e665f6e40164436cae6c0c95e7e4386f7684 |
| Hemgg/AI-vs-Real-Image-Detection | 529bf78d65dc95cc03cd5d44884069b585552fa0 |
| Ateeqq/ai-vs-human-image-detector | 60e82406916921b823616bee33397baab38af3f0 |
| prithivMLmods/AI-vs-Deepfake-vs-Real-Siglip2 | 4b0c6081b9c9d890cf0251d7a5e736adc10f2d49 |

Torchvision backbones: ResNet-50 `IMAGENET1K_V2`. NPR, CNNDetection and
UniversalFakeDetect weights are distributed by their own repos — see
docs/DATA.md. Generation models: sd-turbo and stable-diffusion-v1-5 as
distributed by diffusers at the same date.
