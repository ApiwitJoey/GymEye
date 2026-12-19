"""Build a YOLO dataset (train/val folders + data.yaml) from a Label Studio YOLO export.

- labels: Label Studio names them "<8 hex>-gym_f000110.txt"; the prefix is cut so each
  label has the same name as its image (YOLO pairs image and label by file name)
- images: copied from --images (real files), not from the export, whose images may be links
- split: train / val from the `subset` column of manifest.csv (made by sample_label_frames.py)
- class names and order: from the export's classes.txt (the ids inside the label files)
The export folder is only read, never changed.

Run from repo root:
    python src/datapipeline/label/build_yolo_dataset.py
Then train with (also from repo root):
    yolo detect train data=data/datasets/machines_v1/data.yaml model=yolo11n.pt
"""
import argparse
import os
import re
import shutil
import sys
from collections import Counter

import pandas as pd

NAME_RE = re.compile(r"(gym_f\d{6})\.txt$")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", default="data/label_v1", help="Label Studio YOLO export (classes.txt, labels/)")
    ap.add_argument("--images", default="data/labeling/machines/images", help="folder with the real images")
    ap.add_argument("--manifest", default="data/labeling/machines/manifest.csv")
    ap.add_argument("--out", default="data/datasets/machines_v1")
    ap.add_argument("--force", action="store_true", help="allow writing into an existing --out")
    return ap.parse_args()


def main():
    a = parse_args()
    if os.path.exists(a.out) and not a.force:
        sys.exit(f"{a.out} already exists - pick another --out or pass --force")

    names = [n.strip() for n in open(os.path.join(a.export, "classes.txt"), encoding="utf-8") if n.strip()]
    man = pd.read_csv(a.manifest)
    subset_of = {f[:-4]: s for f, s in zip(man.file, man.subset)}  # "gym_f000110" -> train/val

    # label files, prefix cut
    labels = {}
    for f in sorted(os.listdir(os.path.join(a.export, "labels"))):
        m = NAME_RE.search(f)
        if not m:
            sys.exit(f"unexpected label file name: {f}")
        stem = m.group(1)
        if stem in labels:
            sys.exit(f"two label files for {stem}: {labels[stem]} and {f}")
        labels[stem] = f

    missing = sorted(set(subset_of) - set(labels))
    extra = sorted(set(labels) - set(subset_of))
    if missing or extra:
        sys.exit(f"manifest / labels do not match. no label: {missing[:5]}  not in manifest: {extra[:5]}")

    counts = {"train": Counter(), "val": Counter()}
    n_img = Counter()
    for stem, lf in labels.items():
        sub = subset_of[stem]
        src_img = os.path.join(a.images, stem + ".jpg")
        if not os.path.isfile(src_img) or os.path.getsize(src_img) == 0:
            sys.exit(f"image missing or empty: {src_img}")
        rows = [r.split() for r in open(os.path.join(a.export, "labels", lf), encoding="utf-8") if r.strip()]
        for r in rows:
            c = int(r[0])
            if len(r) != 5 or not 0 <= c < len(names) or not all(0 <= float(v) <= 1 for v in r[1:]):
                sys.exit(f"bad row in {lf}: {r}")
            counts[sub][names[c]] += 1
        for kind in ("images", "labels"):
            os.makedirs(os.path.join(a.out, kind, sub), exist_ok=True)
        shutil.copyfile(src_img, os.path.join(a.out, "images", sub, stem + ".jpg"))
        shutil.copyfile(os.path.join(a.export, "labels", lf), os.path.join(a.out, "labels", sub, stem + ".txt"))
        n_img[sub] += 1

    # no `path:` key -> Ultralytics uses this file's folder (run from repo root)
    with open(os.path.join(a.out, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(f"# built by build_yolo_dataset.py from {a.export}\n")
        f.write("train: images/train\nval: images/val\n")
        f.write(f"nc: {len(names)}\nnames:\n")
        for i, n in enumerate(names):
            f.write(f"  {i}: {n}\n")

    print(f"wrote {a.out}: train {n_img['train']} images, val {n_img['val']} images")
    print(f"{'class':<15}{'train':>7}{'val':>7}")
    for n in names:
        tr, va = counts["train"][n], counts["val"][n]
        note = "  <- no boxes" if tr == 0 else ("  <- not in val" if va == 0 else "")
        print(f"{n:<15}{tr:>7}{va:>7}{note}")


if __name__ == "__main__":
    main()
