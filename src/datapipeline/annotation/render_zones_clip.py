"""Render a short clip of the video with the machine zones drawn on top (WebP / GIF for the README, or MP4).

For each output frame the zones of that moment come from zones_at() in zones.py. When the
time falls in a segment with no zones (camera moving), a banner says so instead.

  --speed 2 plays twice as fast; --fps is the output frame rate, so the script keeps
  every (video fps * speed / fps)-th frame.
  Output type from --out: .webp (animated, ~5x smaller than GIF, shown by GitHub like an image),
  .gif (256 colours max, big: use --width 640), .mp4.

Run from repo root:
    python src/datapipeline/annotation/render_zones_clip.py --start 100 --end 108 --out assets/zones_static.webp
    python src/datapipeline/annotation/render_zones_clip.py --start 205 --end 230 --speed 2 --out assets/zones_camera_move.webp
"""
import argparse
import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zones import load_zones, segment_index_at, zones_at  # noqa: E402

COLORS = {"rack": (255, 0, 200), "bench": (255, 255, 255), "machine": (0, 200, 255)}  # BGR per zone type


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zones", default="configs/zones_auto.json")
    ap.add_argument("--video", default=None, help="default: the video named in the zones file")
    ap.add_argument("--video-offset", type=float, default=0.0,
                    help="full-video second where --video starts (e.g. 300 for gym_b01.mp4)")
    ap.add_argument("--start", type=float, required=True, help="seconds in the full video")
    ap.add_argument("--end", type=float, required=True)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--fps", type=float, default=5.0, help="output frames per second")
    ap.add_argument("--width", type=int, default=960, help="output width in px")
    ap.add_argument("--out", required=True, help=".webp, .gif or .mp4")
    ap.add_argument("--quality", type=int, default=70, help="WebP quality 0-100")
    return ap.parse_args()


def draw(img, zones, seg_idx, t, scale):
    """Zones (scaled to the output size), a timestamp, and a banner when there are no zones."""
    for z in zones:
        pts = (np.asarray(z["polygon"], dtype=np.float32) * scale).astype(np.int32)
        color = COLORS.get(z["type"], (0, 200, 255))
        cv2.polylines(img, [pts], True, color, 2)
        x, y = int(pts[:, 0].min()), int(pts[:, 1].min())
        (tw, th), _ = cv2.getTextSize(z["name"], cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(img, (x, y), (x + tw + 6, y + th + 6), color, -1)
        cv2.putText(img, z["name"], (x + 3, y + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    h, w = img.shape[:2]
    if not zones:
        cv2.rectangle(img, (0, 0), (w, 40), (0, 0, 180), -1)
        cv2.putText(img, "camera moving - zones off", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    label = f"t={t:6.1f}s  view {seg_idx}  {len(zones)} zones"
    cv2.rectangle(img, (0, h - 30), (330, h), (0, 0, 0), -1)
    cv2.putText(img, label, (8, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    return img


def main():
    a = parse_args()
    data = load_zones(a.zones)
    video = a.video or data["video"]
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        sys.exit(f"cannot open {video}")
    vfps = cap.get(cv2.CAP_PROP_FPS)
    every = max(1, int(round(vfps * a.speed / a.fps)))
    f0 = int(round((a.start - a.video_offset) * vfps))
    f1 = int(round((a.end - a.video_offset) * vfps))
    if f0 < 0 or f1 <= f0:
        sys.exit("bad --start/--end (or --video-offset)")
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)

    frames = []
    for f in range(f0, f1):
        if (f - f0) % every:
            cap.grab()
            continue
        ok, img = cap.read()
        if not ok:
            break
        scale = a.width / img.shape[1]
        img = cv2.resize(img, (a.width, int(round(img.shape[0] * scale))), interpolation=cv2.INTER_AREA)
        t = f / vfps + a.video_offset
        seg = segment_index_at(data, t)
        frames.append(draw(img, zones_at(data, t), seg, t, scale))
    cap.release()
    if not frames:
        sys.exit("no frames read")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    ext = os.path.splitext(a.out)[1].lower()
    pil = [Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)) for fr in frames]
    if ext == ".webp":
        pil[0].save(a.out, save_all=True, append_images=pil[1:], duration=int(1000 / a.fps), loop=0,
                    quality=a.quality, method=4)
    elif ext == ".gif":
        # one palette for all frames and no dithering: far smaller files than per-frame palettes
        pal = pil[len(pil) // 2].quantize(colors=96, method=Image.Quantize.MEDIANCUT)
        q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in pil]
        q[0].save(a.out, save_all=True, append_images=q[1:], duration=int(1000 / a.fps), loop=0)
    else:
        h, w = frames[0].shape[:2]
        vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
        for fr in frames:
            vw.write(fr)
        vw.release()
    print(f"wrote {a.out}: {len(frames)} frames, {len(frames) / a.fps:.1f} s, "
          f"{os.path.getsize(a.out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
