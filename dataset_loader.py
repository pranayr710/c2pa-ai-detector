"""
Image dataset backed by a committed split file.

Label convention: 0 = REAL, 1 = AI.

The split files splits/{train,val,test}.csv list every image (path, label)
and are written once by `python make_splits.py`. Training, validation and
evaluation all read them, so the test images are fixed and never trained on.
(The previous loader shuffled the folders with no seed on every run, so the
"val" images of one run could be the training images of another.)
"""

import csv
import os

from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms

SPLIT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "splits")

TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def read_split(split, split_dir=SPLIT_DIR):
    path = os.path.join(split_dir, f"{split}.csv")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found: run `python make_splits.py` first")
    with open(path, newline="") as f:
        return [(row["path"], int(row["label"])) for row in csv.DictReader(f)]


class ImageDataset(Dataset):
    def __init__(self, root_dir="dataset", split="train", split_dir=SPLIT_DIR):
        # Paths in the split files are relative to root_dir's parent (the repo).
        base = os.path.dirname(os.path.abspath(root_dir))
        self.data = [(os.path.join(base, p), y) for p, y in read_split(split, split_dir)]
        self.transform = TRANSFORM

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, label = self.data[idx]
        image = Image.open(img_path).convert("RGB")
        return self.transform(image), label
