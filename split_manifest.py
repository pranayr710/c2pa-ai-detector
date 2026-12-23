"""
split_manifest.py - One seeded, persisted train/val/test split shared by every script.

Previously dataset_loader.py called random.shuffle() without a seed and both
train_all.py and evaluate_models.py rebuilt the split in separate processes,
so most "val" images had been used for training.

Rules implemented here:
  * Split is computed once (seeded) and written to splits/split_manifest.json.
    Later calls only read it; they never overwrite an existing manifest.
  * Duplicates are grouped before splitting, so a group always lands in a
    single split. Groups are formed by (class, lower-case filename stem), e.g.
    ai/1.png + ai/1.jpeg, and by identical file bytes (SHA-256).
  * Stratified by class.

Standard library only, so the leakage check can run without torch.
"""

import hashlib
import json
import os
import random
from collections import defaultdict

IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')
CLASSES = {'real': 0, 'ai': 1}
DEFAULT_MANIFEST = os.path.join('splits', 'split_manifest.json')
SPLITS = ('train', 'val', 'test')


def sniff_format(path):
    """Container format from magic bytes (the extension can lie)."""
    with open(path, 'rb') as f:
        h = f.read(12)
    if h.startswith(b'\xff\xd8\xff'):
        return 'jpeg'
    if h.startswith(b'\x89PNG'):
        return 'png'
    if h.startswith(b'BM'):
        return 'bmp'
    if h[:4] == b'RIFF' and h[8:12] == b'WEBP':
        return 'webp'
    return 'other'


def _sha256(path):
    d = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            d.update(chunk)
    return d.hexdigest()


def scan(root_dir):
    items = []
    for cls in sorted(CLASSES):
        d = os.path.join(root_dir, cls)
        for name in sorted(os.listdir(d)):
            if name.lower().endswith(IMG_EXTS):
                p = os.path.join(d, name)
                items.append({
                    'path': f"{cls}/{name}", 'label': CLASSES[cls], 'class': cls,
                    'stem': os.path.splitext(name)[0].lower(),
                    'format': sniff_format(p), 'sha256': _sha256(p),
                })
    return items


def group_items(items):
    """Union-find over (class, stem) and identical bytes. Returns list of groups."""
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for key in (lambda it: (it['class'], it['stem']), lambda it: it['sha256']):
        first = {}
        for i, it in enumerate(items):
            k = key(it)
            if k in first:
                parent[find(i)] = find(first[k])
            else:
                first[k] = i
    groups = defaultdict(list)
    for i in range(len(items)):
        groups[find(i)].append(items[i])
    return [sorted(g, key=lambda it: it['path']) for g in groups.values()]


def assign_splits(items, seed=42, val_frac=0.15, test_frac=0.15):
    """Deterministic for (items, seed). Each group goes wholly to one split."""
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for g in group_items(items):
        # A cross-class duplicate group would be a labelling error; keep it whole,
        # stratify it under its first item's label and let the leakage check report it.
        by_label[g[0]['label']].append(g)
    out = []
    for label in sorted(by_label):
        groups = sorted(by_label[label], key=lambda g: g[0]['path'])
        rng.shuffle(groups)
        n = sum(len(g) for g in groups)
        n_test, n_val = round(n * test_frac), round(n * val_frac)
        count = 0
        for g in groups:
            split = 'test' if count < n_test else 'val' if count < n_test + n_val else 'train'
            count += len(g)
            for it in g:
                out.append({**it, 'split': split})
    return sorted(out, key=lambda it: it['path'])


def build_manifest(root_dir='dataset', path=DEFAULT_MANIFEST, seed=42,
                   val_frac=0.15, test_frac=0.15):
    """Writes the manifest if it does not exist; never overwrites."""
    if os.path.exists(path):
        raise FileExistsError(f"{path} already exists; delete it deliberately to re-split.")
    entries = assign_splits(scan(root_dir), seed, val_frac, test_frac)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    payload = {'seed': seed, 'val_frac': val_frac, 'test_frac': test_frac,
               'root_dir': root_dir.replace('\\', '/'),
               'grouping': 'class+filename stem, identical SHA-256', 'entries': entries}
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=1)
    os.replace(tmp, path)
    return payload


def load_manifest(path=DEFAULT_MANIFEST):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Create it once with: python split_manifest.py")
    with open(path, encoding='utf-8') as f:
        return json.load(f)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='dataset')
    ap.add_argument('--out', default=DEFAULT_MANIFEST)
    ap.add_argument('--seed', type=int, default=42)
    a = ap.parse_args()
    m = build_manifest(a.root, a.out, a.seed)
    print(f"Wrote {a.out}: {len(m['entries'])} entries, seed {a.seed}")
