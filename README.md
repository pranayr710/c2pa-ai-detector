# C2PA Provenance + AI-Image Detection

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.9+-green.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red.svg)

A media-checking system with two independent kinds of evidence:

1. **C2PA provenance** (`provenance.py`). Reads and validates a real C2PA
   manifest with the official library (`c2pa-python`, i.e. c2pa-rs) and
   reports who signed the file, whether the signature and content hashes
   still verify, and whether the manifest declares AI generation.
2. **A 4-model CNN ensemble** that estimates whether an image is
   AI-generated (CNN3, CNN6, EfficientNet-B0, and a spatial + FFT hybrid,
   with a weighted vote).

> Research manuscript in preparation. Conducted under faculty supervision at Amrita Vishwa Vidyapeetham.

---

## How a file is checked

```
Input image
   │
   ├─► provenance.check_provenance(path)        official C2PA library
   │     has_manifest, signature_valid, signer, signer_trusted,
   │     claims_ai_generated, validation_errors
   │
   └─► ensemble (CNN3 1.0 · CNN6 1.2 · EfficientNet-B0 1.5 · HybridFFT 2.0)
         weighted vote → likely AI / likely not AI + confidence
```

**A valid signature is not "real".** It shows who signed the file and that
it has not changed since. A generator can sign its own AI images, and those
validate too (the `signed.jpg` test fixture is one: valid signature,
`claims_ai_generated: true`). So provenance is reported next to the model
output, never turned into a REAL verdict.

`provenance.py` on the three test fixtures (`tests/fixtures/`):

| file | has_manifest | signature_valid | signer_trusted | claims_ai_generated | validation_errors |
|---|---|---|---|---|---|
| unsigned.jpg | false | false | false | false | — |
| signed.jpg | true | **true** | false (test certificate) | true | `signingCredential.untrusted` |
| tampered.jpg (1 byte changed after signing) | true | **false** | false | true | `signingCredential.untrusted`, `assertion.dataHash.mismatch` |

### The demo seal

Older code (`utils.embed_seal`, `seal_verifier.py`, `verifier.py`) stores
an unsigned SHA-256 hash of the image in PNG text or EXIF. It is **not
C2PA**: anyone can recompute it, so it only catches accidental change. Its
results are labelled `DEMO_SEAL` / `SEAL_INTACT`. Earlier versions called
it C2PA verification and reported an intact seal as "verified real"; both
are corrected. The hand-written JUMBF parser (`c2pa_seal_parser.py`), which
crashed on import, and the stub `crypto_verifier.py` are removed.

---

## Results

Measured on 716 held-out test images (374 real, 342 AI) that training never
read. All four models were retrained on the same split (5 epochs, seed 42).
Every number comes from `results/metrics.json`.

| Model | Params | Accuracy | Precision | Recall | F1 | False positives |
|---|---|---|---|---|---|---|
| CNN3 | 0.12 M | 95.81% | 96.43% | 94.74% | 95.58% | 3.21% |
| CNN6 | 1.57 M | 97.07% | 98.49% | 95.32% | 96.88% | 1.34% |
| EfficientNet-B0 | 4.01 M | 99.72% | 100.00% | 99.42% | 99.71% | 0.00% |
| HybridFFT | 0.71 M | 95.67% | 98.75% | 92.11% | 95.31% | 1.07% |
| **Weighted vote (used by the ensemble mode)** |  | 97.77% | 100.00% | 95.32% | 97.60% | 0.00% |

**Read these as an upper bound, not as real-world accuracy.** The two classes
also differ in subject: real images include bike and maize-kernel photo sets,
while many AI images are character art. A model can score well by recognising
the subject. A 0.12 M parameter network reaching 95.8% suggests the test is
easy. A content-matched test set is still needed.

**The vote is weaker than its best member.** EfficientNet alone misses 2 of 342
AI images and the vote misses 16, because HybridFFT has the largest voting
weight and the lowest accuracy. The weights have not been changed: they should
be chosen on the validation split, not on these test results.

**Earlier figures are withdrawn.** The previous 94.2% accuracy, F1 0.93,
latencies and adversarial-robustness numbers could not be reproduced: the old
loader re-shuffled the data on every run, so evaluation images could overlap
the training images, and no script produced the latency or attack numbers.

### Data split

`splits/split_manifest.json` fixes a 70 / 15 / 15 split of 4,777 images (2,496
real, 2,281 AI; seed 42, stratified by class). Files that share a name or
identical bytes always land in the same split. Every image is resized and
re-encoded as JPEG (quality 90) in training, evaluation and detection, because
file format was a shortcut: AI images are mostly PNG or JPEG, and no real image
is PNG.

```bash
python check_leakage.py      # no file, name or content shared between splits
python train_all.py          # retrain on the train split
python evaluate_models.py    # test split -> results/metrics.json
```

The images themselves are not in this repository.

---

## Installation

```bash
git clone https://github.com/pranayr710/c2pa-ai-detector.git
cd c2pa-ai-detector
pip install -r requirements.txt
python -m pytest            # provenance tests
```

Versions are pinned in `requirements.txt`.

---

## Usage

```bash
# C2PA provenance of any file
python provenance.py path/to/image.jpg

# Interactive menu (single models, ensemble, C2PA + demo seal + ML, video, audio, ...)
python main.py

# Batch directory
python batch_processor.py --input ./media_folder --output ./results

# Real-time webcam
python webcam_detector.py

# Web UI (Next.js)
npm install && npm run dev
# → http://localhost:3000
```

---

## Project Structure

```
.
├── ai_detector.py          # EfficientNet-B0 training
├── ensemble_detector.py    # Weighted voting ensemble
├── provenance.py           # C2PA manifest validation (c2pa-python)
├── seal_verifier.py        # demo seal (unsigned hash) + ML fallback
├── evaluate_models.py      # test split -> results/metrics.json
├── split_manifest.py       # fixed train/val/test split, duplicates grouped
├── check_leakage.py        # checks the split for overlap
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
├── tests/                  # provenance tests + C2PA fixtures
├── app/                    # Next.js frontend
└── docs/                   # Diagrams and result plots
```

---

## Known Limitations

- Test images are not content-matched, so the reported accuracy is an upper bound (see Results).
- `signer_trusted` is false for every signer, since no C2PA trust list is configured.
- Video and audio files are not checked for C2PA manifests.
- Generalisation to generators absent from training has not been measured.
- Robustness to adversarial perturbations has not been measured.

---

## Citation

```
Raparla, M. (2025). Hybrid C2PA + Ensemble CNN Media Authentication System.
Amrita Vishwa Vidyapeetham. Manuscript in preparation.
```

## License

MIT
