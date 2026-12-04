"""
Write splits/{train,val,test}.csv from dataset/real and dataset/ai.

80 / 10 / 10 per class, seed 0, from the sorted file list, so the same
folders always give the same split. Commit the CSVs; do not rerun this
after training unless you retrain.

    python make_splits.py [--root dataset] [--seed 0]
"""

import argparse
import csv
import os
import random

EXTS = (".jpg", ".jpeg", ".png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="dataset")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="splits")
    a = ap.parse_args()

    rows = {"train": [], "val": [], "test": []}
    for label, cls in ((0, "real"), (1, "ai")):
        d = os.path.join(a.root, cls)
        files = sorted(f for f in os.listdir(d) if f.lower().endswith(EXTS))
        random.Random(a.seed).shuffle(files)
        n = len(files)
        cut1, cut2 = int(0.8 * n), int(0.9 * n)
        for split, part in (("train", files[:cut1]), ("val", files[cut1:cut2]), ("test", files[cut2:])):
            rows[split] += [(os.path.join(a.root, cls, f).replace(os.sep, "/"), label) for f in part]

    os.makedirs(a.out, exist_ok=True)
    for split, r in rows.items():
        with open(os.path.join(a.out, f"{split}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "label"])
            w.writerows(r)
        print(f"{split}: {len(r)} images ({sum(y for _, y in r)} AI)")


if __name__ == "__main__":
    main()
