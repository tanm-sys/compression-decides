![Compression Decides · A study of image detector reliability after JPEG recompression](./assets/compression-masthead.svg)

# Compression Decides

**Does an AI-image detector behave the same way after an image has been recompressed?**

I tested eight AI-image detectors before and after JPEG recompression. In the reported comparison, the shared evasion effect largely disappeared after recompression. Compression also changed predictions on unmodified images, so a detector flipping its answer after upload isn't, on its own, evidence of an attack.

[Limitations](docs/LIMITATIONS.md) · [Citation](#04--citation) · [License](LICENSE)

---

### 01 / The finding

![Original JPEG results graph: detector-level and joint evasion rates across the tested JPEG quality settings.](./assets/jpeg-results-swiss.svg)

*Figure 01. The original results, redrawn. The vermilion line shows the lowest rate across the eight detectors at each setting; the other lines show detector-level rates. These results apply to the tested images and processing pipeline.*

| What I compared | What the study found |
| :--- | :--- |
| Predictions before and after recompression | The shared evasion effect seen before recompression did not reliably carry over. |
| Modified images and unmodified controls | Recompression alone could shift detector predictions. |
| Performance across detectors | Results varied by detector and test condition. A result on one pipeline is not a guarantee for another. |

### 02 / Why it matters

If a service resizes or recompresses images, evaluate the detector on what it actually receives. Compare unmodified controls under the same processing pipeline, and report detector-level results alongside any aggregate.

### 03 / Where the result stops

This is a measurement study on a specific set of images, detectors, and processing conditions. It does not show that JPEG makes detectors generally robust, or that a detector’s verdict can establish where an image came from. See the [study limitations](docs/LIMITATIONS.md).

### 04 / Citation

```bibtex
@misc{picktwo2026,
  title  = {Imperceptible, universal, or surviving: pick two},
  year   = {2026},
  note   = {Measurement study of AI-generated-image detectors under platform recompression},
  url    = {https://github.com/tanm-sys/compression-decides}
}
```

---

`RESEARCH / 2026` · [Tanmay Patil](https://github.com/tanm-sys) · [MIT License](LICENSE)
