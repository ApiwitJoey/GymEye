"""Build machine zones automatically: detect machines in the video and write configs/zones_auto.json.

Machines do not move, so instead of trusting one frame we look at many frames of the same
camera view and keep what shows up again and again:
  1. camera views (segments) from the per-second EDA csv: a second is "moving" when the shift
     is > --shift-thr px (on the 320px EDA image), widened by --pad s each side.
     A static stretch is split again when its slow drift adds up to > --max-drift px (full size).
  2. in each view: one frame every --step s (skipping --edge s at both ends) -> RF-DETR
  3. boxes of the same class that overlap across frames (IoU >= --iou) = one machine
  4. keep a machine seen in >= --min-seen of the view's frames
  5. zone box = outer --pct percentile of its boxes' edges: people hide parts of a machine in
     some frames, so the larger boxes are closer to the whole machine (not the max: outliers)
  6. two kept zones of different classes on the same spot (IoU >= --dup-iou): keep the one seen more
  7. save with zones.py (names like squat_rack_1, numbered left to right inside each view),
     plus one preview image per view with the zones drawn

Views shorter than --min-seg s and moving stretches get an empty zone list (= ignore).
Detections are cached in <vis-dir>/detections.csv; --reuse-dets skips detection and only
redoes steps 3-7 (fast, for trying other --min-seen / --pct / --iou).

Run from repo root:
    python src/datapipeline/annotation/build_zones.py
Quick test on the first 5 minutes:
    python src/datapipeline/annotation/build_zones.py --end 300 --out configs/zones_test.json
"""
import argparse
import os
import sys

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zones import ZoneType, save_zones  # noqa: E402

CLASSES = ["bench_machine", "bench_seat", "cable", "lat_pulldown", "seated_row", "squat_rack"]
TYPE_OF = {"squat_rack": ZoneType.RACK, "bench_seat": ZoneType.BENCH}  # the rest -> MACHINE
EDA_WIDTH = 320  # width of the images the EDA shifts were measured on


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", default="data/processed/gym_blur_10fps.mp4")
    ap.add_argument("--eda-csv", default="notebook/output/eda_gym_video.csv")
    ap.add_argument("--weights", default="weights/gymeye-2-rfdetr-small-t1.pt")
    ap.add_argument("--class-offset", type=int, default=1,
                    help="the Roboflow RF-DETR checkpoint gives class ids +1 -> subtract this")
    ap.add_argument("--out", default="configs/zones_auto.json")
    ap.add_argument("--vis-dir", default="notebook/output/zones_auto", help="preview images + detections.csv")
    ap.add_argument("--shift-thr", type=float, default=2.0, help="px on the 320px EDA image")
    ap.add_argument("--pad", type=int, default=2, help="seconds added on each side of a move")
    ap.add_argument("--max-drift", type=float, default=30.0, help="px (full size) of slow drift before a new view")
    ap.add_argument("--min-seg", type=float, default=10.0, help="views shorter than this (s) get no zones")
    ap.add_argument("--edge", type=float, default=1.0, help="seconds skipped at both ends of a view")
    ap.add_argument("--step", type=float, default=2.0, help="seconds between detected frames")
    ap.add_argument("--conf", type=float, default=0.4, help="detection confidence threshold")
    ap.add_argument("--iou", type=float, default=0.3, help="IoU to count two boxes as the same machine")
    ap.add_argument("--min-seen", type=float, default=0.3, help="share of a view's frames a machine must appear in")
    ap.add_argument("--pct", type=float, default=80.0, help="outer percentile of box edges for the zone")
    ap.add_argument("--dup-iou", type=float, default=0.7, help="IoU of two zones (different class) = same spot")
    ap.add_argument("--start", type=float, default=0.0, help="only use the video from this second")
    ap.add_argument("--end", type=float, default=None, help="... up to this second (default: video end)")
    ap.add_argument("--reuse-dets", action="store_true", help="read <vis-dir>/detections.csv, do not detect")
    return ap.parse_args()


# ---------------------------------------------------------------- segments
def find_segments(eda, shift_thr, pad, max_drift, scale):
    """List of (start_sec, static) runs covering the EDA seconds, in order.

    Static runs are cut again when the summed shift since the run's anchor exceeds max_drift.
    """
    moving = np.hypot(eda.dx, eda.dy) > shift_thr
    moving = moving.rolling(2 * pad + 1, center=True, min_periods=1).max().astype(bool).to_numpy()
    t = eda.t.to_numpy()
    dx = eda.dx.to_numpy() * scale
    dy = eda.dy.to_numpy() * scale
    segs = []
    for i in range(len(t)):
        if i == 0 or moving[i] != moving[i - 1]:
            segs.append([t[i], not moving[i]])
            ax = ay = 0.0  # drift since the anchor of the current static run
        elif not moving[i]:
            ax += dx[i]
            ay += dy[i]
            if np.hypot(ax, ay) > max_drift:
                segs.append([t[i], True])
                ax = ay = 0.0
    return segs


def segment_table(segs, t_end, a):
    """DataFrame with start, end, static, and the detection times of each usable view."""
    rows = []
    for k, (s, static) in enumerate(segs):
        e = segs[k + 1][0] if k + 1 < len(segs) else t_end
        use = static and (e - s) >= a.min_seg
        times = np.arange(s + a.edge, e - a.edge + 1e-9, a.step).round(3).tolist() if use else []
        rows.append({"seg": k, "start": float(s), "end": float(e), "static": static, "times": times})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- detection
def detect_all(a, table, fps, n_frames):
    """Read the video once (grab is cheap, decoding every frame is not) and detect at the planned times."""
    from PIL import Image
    from rfdetr import RFDETRSmall

    model = RFDETRSmall(pretrain_weights=a.weights, num_classes=len(CLASSES))
    want = {}  # frame index -> (seg, t)
    for r in table.itertuples():
        for t in r.times:
            want[int(round(t * fps))] = (r.seg, t)
    if not want:
        sys.exit("no frames to detect - check --start/--end/--min-seg")

    cap = cv2.VideoCapture(a.video)
    first, last = min(want), min(max(want), n_frames - 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)  # one seek, then read straight through
    rows, mids = [], {}
    mid_t = {r.seg: r.times[len(r.times) // 2] for r in table.itertuples() if r.times}
    for f in tqdm(range(first, last + 1), desc="frames", unit="f"):
        if f not in want:
            cap.grab()
            continue
        ok, img = cap.read()
        if not ok:
            print(f"could not read frame {f}, stopping")
            break
        seg, t = want[f]
        d = model.predict(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), threshold=a.conf)
        for (x1, y1, x2, y2), c, p in zip(d.xyxy, d.class_id, d.confidence):
            c = int(c) - a.class_offset
            if 0 <= c < len(CLASSES):
                rows.append((seg, t, CLASSES[c], float(p), float(x1), float(y1), float(x2), float(y2)))
        if t == mid_t.get(seg):
            mids[seg] = img
    cap.release()
    dets = pd.DataFrame(rows, columns=["seg", "t", "cls", "conf", "x1", "y1", "x2", "y2"])
    return dets, mids


def read_mid_frames(a, table, fps):
    """Middle detected frame of each view (only needed with --reuse-dets)."""
    cap = cv2.VideoCapture(a.video)
    mids = {}
    for r in table.itertuples():
        if r.times:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(r.times[len(r.times) // 2] * fps)))
            ok, img = cap.read()
            if ok:
                mids[r.seg] = img
    cap.release()
    return mids


# ---------------------------------------------------------------- grouping
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def group_boxes(boxes, thr):
    """Greedy grouping: each box joins the group whose median box it overlaps most (>= thr).

    boxes: list of (t, x1, y1, x2, y2), sorted by time. A group takes at most one box per frame.
    """
    groups = []  # each: {"boxes": [...], "times": set()}
    for t, *b in boxes:
        best, best_iou = None, thr
        for g in groups:
            if t in g["times"]:
                continue
            v = iou(b, np.median(g["boxes"], axis=0))
            if v >= best_iou:
                best, best_iou = g, v
        if best is None:
            groups.append({"boxes": [b], "times": {t}})
        else:
            best["boxes"].append(b)
            best["times"].add(t)
    return groups


def zones_for_segment(dets, n_frames, a):
    """Kept zones of one view: list of dicts with cls, box, seen."""
    cands = []
    for cls, d in dets.groupby("cls"):
        d = d.sort_values("t")
        for g in group_boxes(list(d[["t", "x1", "y1", "x2", "y2"]].itertuples(index=False, name=None)), a.iou):
            seen = len(g["times"]) / n_frames
            if seen < a.min_seen:
                continue
            b = np.asarray(g["boxes"])
            box = [np.percentile(b[:, 0], 100 - a.pct), np.percentile(b[:, 1], 100 - a.pct),
                   np.percentile(b[:, 2], a.pct), np.percentile(b[:, 3], a.pct)]
            cands.append({"cls": cls, "box": box, "seen": seen})
    # same spot under two classes -> keep the one seen more often
    cands.sort(key=lambda z: -z["seen"])
    kept = []
    for z in cands:
        if all(z["cls"] == k["cls"] or iou(z["box"], k["box"]) < a.dup_iou for k in kept):
            kept.append(z)
    return kept


def to_zone_list(kept, w, h):
    """zones.py format; names numbered left to right per class."""
    out, count = [], {}
    for z in sorted(kept, key=lambda z: (z["box"][0] + z["box"][2]) / 2):
        count[z["cls"]] = count.get(z["cls"], 0) + 1
        x1, y1, x2, y2 = [int(round(v)) for v in z["box"]]
        x1, x2 = max(0, x1), min(w - 1, x2)
        y1, y2 = max(0, y1), min(h - 1, y2)
        out.append({"name": f"{z['cls']}_{count[z['cls']]}",
                    "type": TYPE_OF.get(z["cls"], ZoneType.MACHINE).value,
                    "polygon": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
                    "cls": z["cls"], "seen": round(z["seen"], 2)})
    return out


def draw(img, zones, title):
    img = img.copy()
    for z in zones:
        pts = np.asarray(z["polygon"], dtype=np.int32)
        cv2.polylines(img, [pts], True, (0, 0, 255), 3)
        cv2.putText(img, f"{z['name']} {z['seen']:.0%}", (int(pts[0][0]) + 4, int(pts[0][1]) + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    cv2.putText(img, title, (10, img.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
    return img


# ---------------------------------------------------------------- main
def main():
    a = parse_args()
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        sys.exit(f"cannot open {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    duration = n_frames / fps
    t_end = min(a.end, duration) if a.end else duration

    eda = pd.read_csv(a.eda_csv)
    eda = eda[(eda.t >= a.start) & (eda.t < t_end)].reset_index(drop=True)
    if eda.empty:
        sys.exit("no EDA seconds in --start/--end")
    segs = find_segments(eda, a.shift_thr, a.pad, a.max_drift, w / EDA_WIDTH)
    table = segment_table(segs, t_end, a)
    n_static = int((table.times.str.len() > 0).sum())
    print(f"{len(table)} segments, {n_static} views with zones, "
          f"{int(table.times.str.len().sum())} frames to detect")

    os.makedirs(a.vis_dir, exist_ok=True)
    det_path = os.path.join(a.vis_dir, "detections.csv")
    if a.reuse_dets:
        dets = pd.read_csv(det_path)
        mids = read_mid_frames(a, table, fps)
    else:
        dets, mids = detect_all(a, table, fps, n_frames)
        dets.to_csv(det_path, index=False)

    data = {"video": a.video, "frame_size": [w, h], "fps": round(fps, 3),
            "duration_sec": round(duration, 3), "segments": []}
    for r in table.itertuples():
        zl = []
        if r.times:
            zl = to_zone_list(zones_for_segment(dets[dets.seg == r.seg], len(r.times), a), w, h)
            if r.seg in mids:
                title = f"seg {r.seg}  {r.start:.0f}-{r.end:.0f}s  {len(zl)} zones"
                cv2.imwrite(os.path.join(a.vis_dir, f"seg{r.seg:03d}_{int(r.start):04d}s.jpg"),
                            cv2.resize(draw(mids[r.seg], zl, title), (w // 2, h // 2)))
            print(f"seg {r.seg:3d} {r.start:7.1f}-{r.end:7.1f}s  {len(r.times):3d} frames  "
                  + ", ".join(f"{z['name']}({z['seen']:.0%})" for z in zl))
        data["segments"].append({"start_sec": round(r.start, 3), "end_sec": round(r.end, 3), "zones": zl})
    if data["segments"][0]["start_sec"] > 0:  # time before --start: no zones
        data["segments"].insert(0, {"start_sec": 0.0, "end_sec": data["segments"][0]["start_sec"], "zones": []})
    if t_end < duration:  # time after --end: no zones
        data["segments"].append({"start_sec": round(t_end, 3), "end_sec": round(duration, 3), "zones": []})
    save_zones(data, a.out)
    print(f"wrote {a.out} and previews in {a.vis_dir}")


if __name__ == "__main__":
    main()
