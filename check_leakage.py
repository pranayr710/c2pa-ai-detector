"""
check_leakage.py - Assert the persisted split has no file, stem or content overlap.

Usage:
    python check_leakage.py [--manifest splits/split_manifest.json] [--root dataset]

Exits non-zero on any leakage. Prints class x format counts per split so a
format shortcut (e.g. all AI images PNG, all real images JPEG/BMP) is visible.
Standard library only.
"""

import argparse
import os
import sys
from collections import Counter, defaultdict

from split_manifest import DEFAULT_MANIFEST, SPLITS, load_manifest, sniff_format


def check(manifest, root=None):
    entries = manifest['entries']
    errors = []

    paths = Counter(e['path'] for e in entries)
    errors += [f"path listed more than once: {p}" for p, c in paths.items() if c > 1]

    for key, name in ((lambda e: (e['class'], e['stem']), 'class+stem'),
                      (lambda e: e['sha256'], 'identical bytes')):
        where = defaultdict(set)
        for e in entries:
            where[key(e)].add(e['split'])
        bad = [k for k, s in where.items() if len(s) > 1]
        errors += [f"{name} spans splits {sorted(where[k])}: {k}" for k in bad[:20]]
        if len(bad) > 20:
            errors.append(f"... {len(bad) - 20} more {name} overlaps")

    labels = defaultdict(set)
    for e in entries:
        labels[e['sha256']].add(e['class'])
    cross = [h for h, c in labels.items() if len(c) > 1]
    if cross:
        errors.append(f"{len(cross)} identical files appear under both classes (label noise)")

    if root:
        on_disk = set()
        for cls in ('real', 'ai'):
            d = os.path.join(root, cls)
            on_disk |= {f"{cls}/{n}" for n in os.listdir(d)
                        if n.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))}
        missing = set(paths) - on_disk
        unlisted = on_disk - set(paths)
        if missing:
            errors.append(f"{len(missing)} manifest files missing on disk")
        if unlisted:
            errors.append(f"{len(unlisted)} dataset files not in manifest (re-split needed)")
        drift = [e['path'] for e in entries if e['path'] not in missing
                 and sniff_format(os.path.join(root, e['path'])) != e['format']]
        if drift:
            errors.append(f"{len(drift)} files changed format since the manifest was written")
    return errors


def report(manifest):
    entries = manifest['entries']
    fmts = sorted({e['format'] for e in entries})
    print(f"seed={manifest['seed']}  entries={len(entries)}  grouping: {manifest['grouping']}")
    groups = Counter((e['class'], e['stem']) for e in entries)
    print(f"stem groups with >1 file: {sum(1 for c in groups.values() if c > 1)}")
    hdr = f"{'split':<6}{'class':<6}" + ''.join(f"{f:>7}" for f in fmts) + f"{'total':>8}"
    print(hdr)
    for s in SPLITS:
        for cls in ('real', 'ai'):
            c = Counter(e['format'] for e in entries if e['split'] == s and e['class'] == cls)
            print(f"{s:<6}{cls:<6}" + ''.join(f"{c[f]:>7}" for f in fmts) + f"{sum(c.values()):>8}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', default=DEFAULT_MANIFEST)
    ap.add_argument('--root', default='dataset')
    a = ap.parse_args()
    m = load_manifest(a.manifest)
    report(m)
    errors = check(m, a.root if os.path.isdir(a.root) else None)
    for e in errors:
        print("LEAK:", e)
    print("LEAKAGE CHECK:", "FAIL" if errors else "PASS")
    sys.exit(1 if errors else 0)


if __name__ == '__main__':
    main()
