"""Make a copy of a YOLO dataset that keeps only some classes (e.g. drop dumbbell_rack).

- reads --src (made by build_yolo_dataset.py): images/, labels/, data.yaml
- boxes of classes not in --keep are removed; images are all kept (an image with no
  boxes left is still useful: it teaches the model what is background)
- class ids are renumbered 0..N-1 in --keep order, because YOLO needs ids with no gaps
- writes a new data.yaml (nc = N); --src is only read, never changed

Run from repo root:
    python src/datapipeline/label/filter_classes.py
"""
import argparse
import os
import re
import shutil
import sys
from collections import Counter

DEFAULT_KEEP = ["seated_row", "lat_pulldown", "bench_machine", "squat_rack", "bench_seat", "cable"]
NAME_LINE = re.compile(r"^\s+(\d+):\s*(\S+)\s*$")  # "  3: cable" in data.yaml


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default="data/datasets/machines_v1")
    ap.add_argument("--out", default="data/datasets/machines_v1_6cls")
    ap.add_argument("--keep", nargs="+", default=DEFAULT_KEEP, help="class names to keep, in the new id order")
    ap.add_argument("--force", action="store_true", help="allow writing into an existing --out")
    return ap.parse_args()


def read_names(yaml_path):
    """Class names from our own data.yaml (simple 'id: name' lines, so no pyyaml needed)."""
    names = {}
    for line in open(yaml_path, encoding="utf-8"):
        m = NAME_LINE.match(line)
        if m:
            names[int(m.group(1))] = m.group(2)
    if not names or sorted(names) != list(range(len(names))):
        sys.exit(f"could not read class names from {yaml_path}")
    return [names[i] for i in range(len(names))]


def main():
    a = parse_args()
    if os.path.exists(a.out) and not a.force:
        sys.exit(f"{a.out} already exists - pick another --out or pass --force")

    old_names = read_names(os.path.join(a.src, "data.yaml"))
    unknown = [k for k in a.keep if k not in old_names]
    if unknown or len(set(a.keep)) != len(a.keep):
        sys.exit(f"bad --keep. unknown: {unknown}  classes in {a.src}: {old_names}")
    old_to_new = {old_names.index(k): i for i, k in enumerate(a.keep)}

    before = {"train": Counter(), "val": Counter()}
    after = {"train": Counter(), "val": Counter()}
    n_img, n_empty = Counter(), Counter()
    for sub in ("train", "val"):
        lab_dir = os.path.join(a.src, "labels", sub)
        img_dir = os.path.join(a.src, "images", sub)
        for kind in ("images", "labels"):
            os.makedirs(os.path.join(a.out, kind, sub), exist_ok=True)
        for f in sorted(os.listdir(lab_dir)):
            stem = f[:-4]
            src_img = os.path.join(img_dir, stem + ".jpg")
            if not os.path.isfile(src_img):
                sys.exit(f"image missing: {src_img}")
            kept = []
            for r in open(os.path.join(lab_dir, f), encoding="utf-8"):
                r = r.split()
                if not r:
                    continue
                c = int(r[0])
                before[sub][old_names[c]] += 1
                if c in old_to_new:
                    kept.append(" ".join([str(old_to_new[c])] + r[1:]))
                    after[sub][old_names[c]] += 1
            with open(os.path.join(a.out, "labels", sub, f), "w", encoding="utf-8") as fo:
                fo.write("\n".join(kept) + ("\n" if kept else ""))
            shutil.copyfile(src_img, os.path.join(a.out, "images", sub, stem + ".jpg"))
            n_img[sub] += 1
            n_empty[sub] += not kept

    # no `path:` key -> Ultralytics uses this file's folder (run from repo root)
    with open(os.path.join(a.out, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(f"# built by filter_classes.py from {a.src}\n")
        f.write("train: images/train\nval: images/val\n")
        f.write(f"nc: {len(a.keep)}\nnames:\n")
        for i, n in enumerate(a.keep):
            f.write(f"  {i}: {n}\n")

    print(f"wrote {a.out}: train {n_img['train']} images, val {n_img['val']} images "
          f"(no boxes left: train {n_empty['train']}, val {n_empty['val']})")
    print(f"{'class':<15}{'new id':>7}{'train':>12}{'val':>10}")
    for i, n in enumerate(old_names):
        new = str(a.keep.index(n)) if n in a.keep else "-"
        tr = f"{before['train'][n]}->{after['train'][n]}"
        va = f"{before['val'][n]}->{after['val'][n]}"
        print(f"{n:<15}{new:>7}{tr:>12}{va:>10}")


if __name__ == "__main__":
    main()
