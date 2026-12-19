"""Pick frames from the gym video to label machines (option C), and export them.

Uses the per-second EDA csv (t, dx, dy, people, ...) and data/splits/blocks.csv.

Steps:
  1. camera "moving" = shift > --shift-thr px (on the 320px EDA image), widened by --pad s each side
  2. static stretches between moves = camera views
  3. keep only dev blocks, drop --edge s at both ends of each view
  4. frames per view = clip(round(sqrt(seconds) / 2), 2, 10)
     half from the emptiest seconds (machines visible), half from the busiest (occlusion),
     at least --min-gap s apart
  5. val = whole views (not random frames) so near-identical frames never sit in train and val
  6. write full-size JPGs + manifest.csv

Run from repo root:
    python <path>/sample_label_frames.py
"""
import argparse
import math
import os

import cv2
import numpy as np
import pandas as pd


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eda-csv", default="notebook/output/eda_gym_video.csv")
    ap.add_argument("--blocks", default="data/splits/blocks.csv")
    ap.add_argument("--video", default="data/processed/gym_blur_10fps.mp4")
    ap.add_argument("--out", default="data/labeling/machines")
    ap.add_argument("--shift-thr", type=float, default=2.0, help="px on the 320px EDA image")
    ap.add_argument("--pad", type=int, default=2, help="seconds added on each side of a move")
    ap.add_argument("--edge", type=int, default=3, help="seconds dropped at both ends of a view")
    ap.add_argument("--min-gap", type=float, default=20.0, help="min seconds between picked frames")
    ap.add_argument("--val-frac", type=float, default=0.15, help="target share of frames in val")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="print the plan, write nothing")
    return ap.parse_args()


def find_views(df, shift_thr, pad):
    """Label each second with a view id; moving seconds get view = -1."""
    moving = np.hypot(df.dx, df.dy) > shift_thr
    moving = moving.rolling(2 * pad + 1, center=True, min_periods=1).max().astype(bool)
    run = (moving != moving.shift()).cumsum()  # new id every time moving flips
    view = run.where(~moving, -1)
    # renumber static runs 0, 1, 2, ...
    ids = {r: k for k, r in enumerate(sorted(view[view >= 0].unique()))}
    return view.map(lambda v: ids.get(v, -1))


def assign_blocks(df, blocks):
    """Block id and split for each second, from start_s/end_s in blocks.csv."""
    if blocks["split"].isna().any() or (blocks["split"].astype(str).str.strip() == "").any():
        raise SystemExit("blocks.csv: fill the 'split' column (dev / held_out) for every block first")
    edges = blocks["start_s"].to_numpy()
    idx = np.searchsorted(edges, df.t.to_numpy(), side="right") - 1
    df["block"] = blocks["block_id"].to_numpy()[idx]
    df["split"] = blocks["split"].to_numpy()[idx]
    return df


def pick_times(cand, n, min_gap):
    """Half emptiest, half busiest seconds, keeping min_gap between all picks."""
    picked = []

    def take(order, k):
        for t in order:
            if k == 0:
                break
            if all(abs(t - p) >= min_gap for p in picked):
                picked.append(t)
                k -= 1

    n_low = math.ceil(n / 2)
    # tie-break by time so the result does not depend on row order
    take(cand.sort_values(["people", "t"]).t, n_low)
    take(cand.sort_values(["people", "t"], ascending=[False, True]).t, n - len(picked))
    return sorted(picked)


def main():
    a = parse_args()
    df = pd.read_csv(a.eda_csv)
    blocks = pd.read_csv(a.blocks)
    df["view"] = find_views(df, a.shift_thr, a.pad)
    df = assign_blocks(df, blocks)

    # trim edges of each view (on the whole view, before dropping held-out seconds)
    static = df[df.view >= 0].copy()
    lim = static.groupby("view").t.agg(["min", "max"])
    static = static.join(lim, on="view")
    static = static[(static.t >= static["min"] + a.edge) & (static.t <= static["max"] - a.edge)]
    dev = static[static.split == "dev"]

    rows = []
    for view, cand in dev.groupby("view"):
        n = int(np.clip(round(math.sqrt(len(cand)) / 2), 2, 10))
        times = pick_times(cand, n, a.min_gap)
        if len(times) < n:
            print(f"view {view}: only {len(times)}/{n} frames fit with min-gap {a.min_gap}s")
        sel = cand.set_index("t").loc[times]
        for t, r in sel.iterrows():
            rows.append(dict(t=t, view=view, block=r.block, people=int(r.people)))
    man = pd.DataFrame(rows)

    # val = whole views, random (seeded) until val_frac of frames is reached
    rng = np.random.default_rng(a.seed)
    counts = man.groupby("view").size()
    val_views, total = [], len(man)
    for v in rng.permutation(counts.index.to_numpy()):
        if counts.loc[val_views].sum() >= a.val_frac * total:
            break
        if counts[v] + counts.loc[val_views].sum() <= 0.3 * total:  # never more than 30%
            val_views.append(v)
    man["subset"] = np.where(man.view.isin(val_views), "val", "train")

    held_only = sorted(set(static[static.split != "dev"].view) - set(dev.view))
    print(f"views: {df.view.max() + 1} total, {dev.view.nunique()} in dev, "
          f"{len(held_only)} only in held-out {held_only}")
    print(f"frames: {total} ({(man.subset == 'train').sum()} train / {(man.subset == 'val').sum()} val, "
          f"val views {sorted(int(v) for v in val_views)})")
    print(man.groupby(["view", "subset"]).agg(frames=("t", "size"), people_min=("people", "min"),
                                              people_max=("people", "max")).to_string())
    if a.dry_run:
        return

    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    img_dir = os.path.join(a.out, "images")
    os.makedirs(img_dir, exist_ok=True)
    files = []
    for t in man.t:
        idx = int(round(t * fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            raise SystemExit(f"could not read frame {idx} (t={t:.1f}s)")
        name = f"gym_f{idx:06d}.jpg"
        cv2.imwrite(os.path.join(img_dir, name), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        files.append(name)
    cap.release()
    man.insert(0, "file", files)
    man["frame_idx"] = [int(f[5:11]) for f in files]
    man.to_csv(os.path.join(a.out, "manifest.csv"), index=False)
    print(f"wrote {len(files)} images + manifest.csv to {a.out}")


if __name__ == "__main__":
    main()
