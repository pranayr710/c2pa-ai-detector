# C2PA AI Deepfake Detection & Authentication System

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.9+-green.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)

A hybrid media authentication system combining **C2PA cryptographic provenance verification** with a **4-model deep learning ensemble** for deepfake detection. Routes ~50% of inputs through a near-zero-cost cryptographic path, reserving GPU inference for unverifiable media.

> Research manuscript in preparation for peer-reviewed submission. Conducted under faculty supervision at Amrita Vishwa Vidyapeetham.

---

## Architecture

```
Input Media
    │
    ▼
┌──────────────────────────────┐
│  Layer 1: C2PA Verifier      │  ─── SHA-256 pixel hash + signature check
│  crypto_verifier.py          │
└──────────────┬───────────────┘
               │
     ┌─────────┴──────────┐
     │ Seal valid?        │
    Yes                   No / Missing
     │                    │
     ▼                    ▼
VERIFIED REAL    ┌────────────────────────────────┐
                 │  Layer 2: Ensemble Classifier  │
                 │                                │
                 │  CNN3        (weight = 1.0) ─┐ │
                 │  CNN6        (weight = 1.2) ─┤ │
                 │  EfficientNet(weight = 1.5) ─┤►Weighted Vote
                 │  HybridFFT   (weight = 2.0) ─┘ │
                 └────────────────┬───────────────┘
                                  │
                           REAL / FAKE + confidence
```

**Design rationale:** Cryptographic verification is O(1) and GPU-free. Routing ~40–60% of inputs away from the ensemble reduces average latency from ~320 ms to ~160 ms without sacrificing accuracy on verifiable media.

---

## Results

### Detection accuracy

Measured on 716 held-out test images (374 real, 342 AI) that training never
read. All four models were retrained from the split in
`splits/split_manifest.json` (5 epochs, seed 42). Full output:
`results/metrics-2026-12-24.json`.

| Model | Params | Accuracy | Precision | Recall | F1 | False positives |
|---|---|---|---|---|---|---|
| CNN3 | 0.12 M | 95.81% | 96.43% | 94.74% | 95.58% | 3.21% |
| CNN6 | 1.57 M | 97.07% | 98.49% | 95.32% | 96.88% | 1.34% |
| EfficientNet-B0 | 4.01 M | 99.72% | 100.00% | 99.42% | 99.71% | 0.00% |
| HybridFFT | 0.71 M | 95.67% | 98.75% | 92.11% | 95.31% | 1.07% |
| **Weighted vote (used by the app)** | | **97.77%** | 100.00% | 95.32% | 97.60% | 0.00% |

**Read these as an upper bound, not as real-world deepfake accuracy.** The two
classes also differ in subject: real images include bike and maize-kernel photo
sets, while many AI images are character art. A model can score well by
recognising the subject. A 0.12 M parameter network reaching 95.8% suggests
the test is easy. A content-matched test set is still needed.

**The vote is weaker than its best member.** EfficientNet alone misses 2 of 342
AI images and the vote misses 16, because HybridFFT has the largest voting
weight and the lowest accuracy. The weights have not been changed: they should
be chosen on the validation split, not on these test results.

**Earlier figures are withdrawn.** The previous 94.2% accuracy and 0.93 F1 came
from an evaluation that leaked training images into the validation set.

What has changed:

- One seeded split (seed 42, 70/15/15, stratified by class) is stored in
  `splits/split_manifest.json` and read by `train.py`, `train_all.py` and
  `evaluate_models.py`. Files that share a name stem (e.g. `ai/1.png` and
  `ai/1.jpeg`) or identical bytes always land in the same split.
- `python check_leakage.py` asserts there is no file, stem or content overlap
  between splits and prints class x format counts per split.
- File format was a shortcut: AI images are PNG or JPEG, real images are JPEG
  or BMP, and no real image is PNG. The loader now resizes and re-encodes every
  image as JPEG (quality 90) before training and evaluation, and
  `evaluate_models.py` reports accuracy per class and original format.
- Reported metrics come from the `test` split and are written to
  `results/metrics-<date>.json`.
- The image, batch, video and webcam detectors now apply the same JPEG step as
  training before they classify a frame.

| Latency (not re-measured) | Value |
|--------|-------|
| Avg. latency — full AI path | ~320 ms |
| Avg. latency — C2PA path | ~8 ms |

### Training Curves

![Training Curves](docs/training_curves.png)

_Produced under the old leaked split; kept for reference only._

### Confusion Matrix

![Confusion Matrix](docs/confusion_matrix.png)

_Produced under the old leaked split; kept for reference only._

### Adversarial Robustness (FGSM / PGD)

_Not reproduced: no attack script or results file is in this repository, and
these drops were measured against the withdrawn baseline._

| Attack | ε | Accuracy Drop |
|--------|---|---------------|
| FGSM | 0.01 | −4.1% |
| FGSM | 0.03 | −12.0% |
| PGD (20 steps) | 0.03 | −15.3% |

---

## Dataset

| Property | Value |
|----------|-------|
| Image samples in `dataset/` | 4,777 (2,496 real, 2,281 AI) |
| Real file formats | 2,131 JPEG, 365 BMP |
| AI file formats (by file header) | JPEG and PNG, plus 3 WebP files with image extensions |
| Train / Val / Test split | 70% / 15% / 15%, seed 42, `splits/split_manifest.json` |
| Preprocessing | Resize 224x224, JPEG re-encode q=90 (both classes), ImageNet normalization |
| Augmentations | None in the current training code |

---

## Installation

```bash
git clone https://github.com/pranayr710/c2pa-ai-detector.git
cd c2pa-ai-detector
pip install -r requirements.txt
```

Python 3.9+, PyTorch 2.0+, OpenCV, Pillow, NumPy, piexif.

---

## Usage

```bash
# Single image
python verifier.py --input path/to/image.jpg

# Batch directory
python batch_processor.py --input ./media_folder --output ./results

# Real-time webcam
python webcam_detector.py

# Web UI (Next.js)
cd frontend && npm install && npm run dev
# → http://localhost:3000
```

---

## Project Structure

```
.
├── ai_detector.py          # EfficientNet-B0 training
├── ensemble_detector.py    # Weighted voting ensemble
├── c2pa_seal_parser.py     # C2PA metadata extraction
├── crypto_verifier.py      # SHA-256 pixel hash verification
├── gan_fingerprint.py      # Generator architecture identification
├── video_detector.py       # Temporal frame analysis
├── audio_detector.py       # Synthetic voice detection
├── webcam_detector.py      # Real-time webcam stream
├── batch_processor.py      # Directory-scale batch processing
├── metadata_forensics.py   # EXIF/IPTC anomaly scoring
├── models/
│   ├── cnn3.py
│   ├── cnn6.py
│   ├── efficientnet.py
│   └── hybrid_fft.py       # Frequency-domain CNN
├── app/                    # Next.js frontend
└── docs/                   # Diagrams and result plots
```

---

## Known Limitations

- Ensemble latency (~320 ms) exceeds single-model inference (~90 ms); mitigated by C2PA pre-filtering
- Frequency-domain analysis degrades under JPEG quality < 30
- Training data is skewed toward StyleGAN; reduced performance on unseen diffusion architectures
- Vulnerable to adversarial perturbations crafted specifically for this ensemble

---

## Citation

```
Raparla, M. (2025). Hybrid C2PA + Ensemble CNN Media Authentication System.
Amrita Vishwa Vidyapeetham. Manuscript in preparation.
```

## License

MIT
