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

**Detection accuracy is not reported yet.** Earlier versions of this README
quoted 94.2% accuracy, F1 0.93, per-model accuracies, latencies and
adversarial-robustness numbers. None of them could be reproduced from the
repository: the data loader re-shuffled the dataset with no seed on every
run, so the evaluation images could overlap the training images, and no
script produced the latency or attack numbers. They have been removed.

To produce numbers that hold up:

```bash
python make_splits.py        # splits/{train,val,test}.csv, seed 0, 80/10/10 per class; commit them
python train_all.py          # retrain on splits/train.csv (the current weights predate the split)
python evaluate_models.py    # every model + the weighted vote on splits/test.csv -> results/metrics.json
```

Only numbers in `results/metrics.json` belong in this README.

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
├── make_splits.py          # fixed train/val/test CSVs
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

- No detection metric is reproduced yet (see Results).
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
