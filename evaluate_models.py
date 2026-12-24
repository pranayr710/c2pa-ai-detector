"""
Evaluate each model and the weighted ensemble on the committed test split
and write results/metrics.json. The README quotes numbers from that file
only.

    python check_leakage.py          # split has no shared files
    python evaluate_models.py        # -> results/metrics.json
"""

import argparse
import json
import os
import platform
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader

from dataset_loader import ImageDataset
from models.cnn3 import CNN3
from models.cnn6 import CNN6
from models.efficientnet import EfficientNetB0
from models.hybrid_fft import HybridFFT
from split_manifest import DEFAULT_MANIFEST

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# name: (weights, class, ensemble vote weight)
MODELS = {
    "CNN3": ("cnn3.pth", CNN3, 1.0),
    "CNN6": ("cnn6.pth", CNN6, 1.2),
    "EfficientNet-B0": ("efficientnet.pth", EfficientNetB0, 1.5),
    "HybridFFT": ("hybrid.pth", HybridFFT, 2.0),
}


def ai_probabilities(model, loader):
    """P(AI) per image, the labels, and the mean latency per image in ms."""
    model.eval()
    probs, labels, seconds = [], [], 0.0
    with torch.no_grad():
        for x, y in loader:
            t = time.perf_counter()
            p = F.softmax(model(x.to(DEVICE)), dim=1)[:, 1]
            seconds += time.perf_counter() - t
            probs.append(p.cpu().numpy())
            labels.append(y.numpy())
    y = np.concatenate(labels)
    return np.concatenate(probs), y, 1000 * seconds / len(y)


def metrics(y, p_ai, pred=None):
    if pred is None:
        pred = (p_ai >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "auroc": float(roc_auc_score(y, p_ai)) if len(set(y)) == 2 else None,
        "false_positive_rate": float(fp / max(fp + tn, 1)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def accuracy_by_format(y, pred, formats):
    """Accuracy per class and original file format; exposes a format shortcut."""
    out = {}
    for fmt in sorted(set(formats)):
        for cls, label in (("real", 0), ("ai", 1)):
            m = (formats == fmt) & (y == label)
            if m.any():
                out[f"{cls}/{fmt}"] = {"n": int(m.sum()), "accuracy": float((pred[m] == label).mean())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="results/metrics.json")
    a = ap.parse_args()
    torch.manual_seed(0)

    ds = ImageDataset("dataset", split=a.split)
    loader = DataLoader(ds, batch_size=16, shuffle=False)

    formats = np.array(ds.source_formats())
    out = {"split": a.split, "manifest": DEFAULT_MANIFEST.replace(os.sep, "/"),
           "jpeg_reencode_quality": ds.jpeg_quality, "n_images": len(ds), "device": DEVICE,
           "platform": platform.platform(), "models": {}}
    votes, soft, total = 0.0, 0.0, 0.0
    for name, (path, cls, w) in MODELS.items():
        model = cls().to(DEVICE)
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        p, y, ms = ai_probabilities(model, loader)
        out["models"][name] = {**metrics(y, p), "ms_per_image": ms,
                               "accuracy_by_format": accuracy_by_format(y, (p >= 0.5).astype(int), formats),
                               "params_millions": sum(t.numel() for t in model.parameters()) / 1e6}
        print(name, {k: round(v, 4) for k, v in out["models"][name].items() if isinstance(v, float)})
        votes = votes + w * (p >= 0.5)
        soft, total = soft + w * p, total + w
    # ensemble_detector.py: weighted hard vote, AI wins only with more than
    # half the weight. AUROC uses the weighted mean probability.
    out["models"]["Ensemble (weighted vote)"] = metrics(
        y, soft / total, pred=(votes > total / 2).astype(int))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
