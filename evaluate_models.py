import datetime
import json
import os

import torch
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
import matplotlib.pyplot as plt
import numpy as np

from dataset_loader import ImageDataset
from ensemble_detector import MODEL_CONFIGS
from split_manifest import DEFAULT_MANIFEST
from models.cnn3 import CNN3
from models.cnn6 import CNN6
from models.efficientnet import EfficientNetB0
from models.hybrid_fft import HybridFFT

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

MODELS = {
    "CNN-3": ("cnn3.pth", CNN3),
    "CNN-6": ("cnn6.pth", CNN6),
    "EfficientNet-B0": ("efficientnet.pth", EfficientNetB0),
    "Hybrid": ("hybrid.pth", HybridFFT),
}


# =====================================================
# LOAD DATASET
# =====================================================

# Reported metrics use the held-out "test" split of splits/split_manifest.json,
# which training never reads ("val" is for monitoring during training).
dataset = ImageDataset("dataset", split="test")
loader = DataLoader(dataset, batch_size=16, shuffle=False)
FORMATS = np.array(dataset.source_formats())
MANIFEST_MTIME = os.path.getmtime(DEFAULT_MANIFEST)


# =====================================================
# EVALUATION FUNCTION
# =====================================================

def evaluate_model(model, loader):
    y_true, y_pred = [], []

    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()

            y_pred.extend(preds)
            y_true.extend(labels.numpy())

    return np.array(y_true), np.array(y_pred)


# =====================================================
# METRICS COMPUTATION
# =====================================================

results = {}
predictions = {}

for name, (path, model_class) in MODELS.items():
    print(f"\nEvaluating {name}")

    model = model_class().to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))

    y_true, y_pred = evaluate_model(model, loader)
    predictions[path] = y_pred

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn)

    # Accuracy per original container format and class: exposes a format shortcut.
    per_format = {}
    for fmt in sorted(set(FORMATS)):
        for cls, lab in (("real", 0), ("ai", 1)):
            m = (FORMATS == fmt) & (y_true == lab)
            if m.any():
                per_format[f"{cls}/{fmt}"] = {"n": int(m.sum()),
                                              "accuracy": float((y_pred[m] == lab).mean() * 100)}

    results[name] = {
        "accuracy": acc * 100,
        "precision": prec * 100,
        "recall": rec * 100,
        "f1": f1 * 100,
        "fpr": fpr * 100,
        "params": sum(p.numel() for p in model.parameters()) / 1e6,
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "per_class_format_accuracy": per_format,
        "weights": path,
        # Weights older than the manifest were trained on the old unseeded split and
        # have seen most of this test set: their numbers are not valid.
        "weights_trained_on_manifest_split": os.path.getmtime(path) > MANIFEST_MTIME,
    }

# The app's weighted vote (ensemble_detector.py) over the same predictions.
votes = sum(np.where(predictions[path] == 1, weight, -weight) for _, _, path, weight in MODEL_CONFIGS)
y_vote = (votes > 0).astype(int)
tn, fp, fn, tp = confusion_matrix(y_true, y_vote, labels=[0, 1]).ravel()
ensemble = {
    "accuracy": accuracy_score(y_true, y_vote) * 100,
    "precision": precision_score(y_true, y_vote) * 100,
    "recall": recall_score(y_true, y_vote) * 100,
    "f1": f1_score(y_true, y_vote) * 100,
    "fpr": fp / (fp + tn) * 100,
    "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
}
print("Ensemble vote:", ensemble)

os.makedirs("results", exist_ok=True)
out_path = os.path.join("results", f"metrics-{datetime.date.today().isoformat()}.json")
with open(out_path, "w") as f:
    json.dump({"split": "test", "n": int(len(dataset)), "manifest": DEFAULT_MANIFEST,
               "jpeg_reencode_quality": dataset.jpeg_quality, "models": results, "ensemble": ensemble}, f, indent=2)
print("Saved metrics ->", out_path)
for name, r in results.items():
    if not r["weights_trained_on_manifest_split"]:
        print(f"WARNING: {name} weights predate the split manifest; retrain before reporting.")


# =====================================================
# PRINT TABLE (PAPER READY)
# =====================================================

print("\n================= MODEL COMPARISON =================")
print(f"{'Model':<18}{'Params(M)':<10}{'Acc%':<8}{'Prec%':<8}{'Recall%':<8}{'F1%':<8}{'FPR%':<8}")

for name, r in results.items():
    print(f"{name:<18}{r['params']:<10.2f}{r['accuracy']:<8.2f}{r['precision']:<8.2f}{r['recall']:<8.2f}{r['f1']:<8.2f}{r['fpr']:<8.2f}")


# =====================================================
# GRAPH 1 — ACCURACY COMPARISON
# =====================================================

models = list(results.keys())
accuracy = [results[m]["accuracy"] for m in models]

plt.figure()
plt.bar(models, accuracy)
plt.ylabel("Accuracy (%)")
plt.title("Accuracy Comparison")
plt.show()


# =====================================================
# GRAPH 2 — ACCURACY vs INFERENCE COST (PARAMS)
# =====================================================

params = [results[m]["params"] for m in models]

plt.figure()
plt.scatter(params, accuracy)
for i, m in enumerate(models):
    plt.text(params[i], accuracy[i], m)
plt.xlabel("Model Parameters (Million)")
plt.ylabel("Accuracy (%)")
plt.title("Accuracy vs Model Complexity")
plt.show()


# =====================================================
# GRAPH 3 — FALSE POSITIVE RATE
# =====================================================

fpr = [results[m]["fpr"] for m in models]

plt.figure()
plt.bar(models, fpr)
plt.ylabel("False Positive Rate (%)")
plt.title("False Positive Rate Comparison")
plt.show()
