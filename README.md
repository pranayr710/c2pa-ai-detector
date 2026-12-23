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

**Previous figures withdrawn.** The earlier accuracy (94.2%), F1 (0.93),
precision, recall and per-model accuracies came from an evaluation that leaked
training data: the train/val split was reshuffled without a seed in every
process, so most "validation" images had been used for training. No results
file backed those numbers. Re-evaluation is pending.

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
  `results/metrics-<date>.json`. The current `.pth` weights predate the new
  split, so they must be retrained before any number is reported.

Known remaining confound: the two classes also differ in content (real images
include bike and maize-kernel photo sets, many AI images are character art),
so a model can still separate them by subject matter. Treat any new accuracy as
an upper bound until a content-matched test set is added.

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
