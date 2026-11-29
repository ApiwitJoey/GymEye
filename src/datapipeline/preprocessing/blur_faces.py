"""GymEye Step 0 - blur people's FACES in a gym video (single-file script).

How it works
  1. YOLO-pose finds every person + 17 body keypoints.
  2. Face box = built from nose/eyes (+ ears for size). Only blurred when the face
     is at least partly visible (nose or an eye detected). Back of the head
     (only ears / nothing visible) is NOT blurred, unless --fallback is set.
  3. Each face box stays blurred for a few extra frames (--persist) because
     detections flicker frame to frame.

Speed
  - Frames are decoded in a background thread while the model runs.
  - Frames are sent to the model in batches (--batch).
  - No preview window unless --show.
  - On a CUDA GPU (e.g. Colab) use --device 0: half precision is turned on automatically.

Requirements
  pip install ultralytics opencv-python tqdm      (+ ffmpeg on PATH for small H.264 output)

Examples
  # quick 60 s test with live preview, ~15 fps output
  python blur_faces.py -i data/raw/gym_video.mp4 -o data/processed/test_60s.mp4 --duration 60 --stride 4 --show
  # full video, fastest settings
  python blur_faces.py -i data/raw/gym_video.mp4 -o data/processed/gym_blur_15fps.mp4 --stride 4 --batch 8
"""
from __future__ import annotations

import argparse
import queue
import shutil
import subprocess
import threading
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4  # COCO keypoint indices


# ----------------------------------------------------------------- video I/O
class FFmpegWriter:
    """Pipe raw BGR frames into ffmpeg -> H.264 mp4. Falls back to OpenCV mp4v."""

    def __init__(self, path: str, w: int, h: int, fps: float, crf: int = 20):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.proc, self.cvw = None, None
        if shutil.which("ffmpeg"):
            cmd = ["ffmpeg", "-y", "-loglevel", "error",
                   "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.4f}", "-i", "-",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", path]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        else:
            print("[warn] ffmpeg not found -> OpenCV mp4v (larger file)")
            self.cvw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    def write(self, frame: np.ndarray) -> None:
        if self.proc:
            try:
                self.proc.stdin.write(frame.tobytes())
            except OSError:
                self.proc.wait()
                err = self.proc.stderr.read().decode(errors="ignore") if self.proc.stderr else ""
                raise RuntimeError(f"ffmpeg stopped (exit {self.proc.returncode}): {err.strip()}") from None
        else:
            self.cvw.write(frame)

    def close(self) -> None:
        if self.proc:
            if self.proc.stdin and not self.proc.stdin.closed:
                try:
                    self.proc.stdin.close()
                except OSError:
                    pass
            self.proc.wait()
        elif self.cvw:
            self.cvw.release()


def frame_reader(path: str, start: int, end: int, stride: int, q: queue.Queue) -> None:
    """Background thread: decode only the frames we keep and push them to the queue."""
    cap = cv2.VideoCapture(path)
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for idx in range(start, end):
        if not cap.grab():                      # grab() without decoding skipped frames
            break
        if (idx - start) % stride:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        q.put(frame)
    cap.release()
    q.put(None)                                 # end-of-stream marker


# ----------------------------------------------------------------- face boxes
def face_boxes(result, kpt_conf: float, pad: float, fallback: bool) -> list[tuple[int, int, int, int]]:
    """One (x1, y1, x2, y2) face box per person whose face is (partly) visible."""
    out = []
    if result.boxes is None or len(result.boxes) == 0:
        return out
    xyxy = result.boxes.xyxy.cpu().numpy()
    kp = result.keypoints
    if kp is None or kp.conf is None:
        return out
    kxy, kcf = kp.xy.cpu().numpy(), kp.conf.cpu().numpy()

    for i, (x1, y1, x2, y2) in enumerate(xyxy):
        bw, bh = x2 - x1, y2 - y1
        p, ok = kxy[i], kcf[i] > kpt_conf
        face = [k for k in (NOSE, L_EYE, R_EYE) if ok[k]]

        if not face:                            # back of head, or keypoints too weak
            if fallback:
                out.append((int(x1), int(y1), int(x2), int(y1 + bh * 0.2)))
            continue

        # estimate face width from whichever distances are available
        widths = []
        if ok[L_EYE] and ok[R_EYE]:
            widths.append(np.linalg.norm(p[L_EYE] - p[R_EYE]) * 2.3)   # eyes ~ 0.43 of face width
        if ok[L_EAR] and ok[R_EAR]:
            widths.append(abs(p[L_EAR][0] - p[R_EAR][0]) * 1.0)       # ear to ear ~ face width
        if ok[NOSE]:
            for e in (L_EYE, R_EYE):
                if ok[e]:
                    widths.append(np.linalg.norm(p[NOSE] - p[e]) * 3.0)  # works for side profile
        fw = max(widths) if widths else bw * 0.25
        fw = float(np.clip(fw, bw * 0.12, bw * 0.6)) * (1 + pad)
        fw = max(fw, 10.0)

        cx, cy = p[face].mean(axis=0)
        # eyes sit above the box centre, chin below -> box is taller under the eyes
        out.append((int(cx - fw / 2), int(cy - fw * 0.55), int(cx + fw / 2), int(cy + fw * 0.70)))
    return out


def anonymize(frame: np.ndarray, box, method: str) -> None:
    h, w = frame.shape[:2]
    x1, y1 = max(0, box[0]), max(0, box[1])
    x2, y2 = min(w, box[2]), min(h, box[3])
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    roi = frame[y1:y2, x1:x2]
    if method == "pixelate":
        small = cv2.resize(roi, (4, 4), interpolation=cv2.INTER_LINEAR)
        frame[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    elif method == "solid":
        frame[y1:y2, x1:x2] = 40
    else:  # gaussian
        k = max(31, (min(x2 - x1, y2 - y1) // 2) | 1)
        frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)


# ----------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("-o", "--output", required=True)
    ap.add_argument("--model", default="yolo11n-pose.pt", help="auto-downloads; .onnx/.engine exports also work")
    ap.add_argument("--imgsz", type=int, default=1280, help="detector input size: bigger finds small/far people, slower")
    ap.add_argument("--conf", type=float, default=0.20, help="low on purpose: a missed person = a privacy leak")
    ap.add_argument("--kpt-conf", type=float, default=0.30)
    ap.add_argument("--pad", type=float, default=0.25, help="extra margin around the face (0.25 = +25%%)")
    ap.add_argument("--method", choices=["pixelate", "gaussian", "solid"], default="pixelate")
    ap.add_argument("--persist", type=int, default=2, help="keep each blur box N extra processed frames")
    ap.add_argument("--fallback", action="store_true",
                    help="also blur top of body when no face keypoint is found (safer, blurs more)")
    ap.add_argument("--stride", type=int, default=1, help="keep every Nth frame (60fps video + stride 4 -> 15fps)")
    ap.add_argument("--batch", type=int, default=8, help="frames per model call")
    ap.add_argument("--start", type=float, default=0.0, help="start time (s)")
    ap.add_argument("--duration", type=float, default=None, help="seconds to process (for tests)")
    ap.add_argument("--device", default=None, help="'cpu', '0' for CUDA GPU, default auto")
    ap.add_argument("--show", action="store_true", help="live preview window, q to stop")
    args = ap.parse_args()

    from ultralytics import YOLO
    model = YOLO(args.model)

    cap = cv2.VideoCapture(args.input)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {args.input}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    start = int(args.start * fps)
    end = total if args.duration is None else min(total, start + int(args.duration * fps))
    stride = max(1, args.stride)
    n_out = (end - start + stride - 1) // stride

    print(f"input  {W}x{H} @ {fps:.2f} fps, frames {start}-{end}")
    print(f"output {W}x{H} @ {fps / stride:.2f} fps, {n_out} frames -> {args.output}")

    q: queue.Queue = queue.Queue(maxsize=args.batch * 4)
    threading.Thread(target=frame_reader, args=(args.input, start, end, stride, q), daemon=True).start()
    writer = FFmpegWriter(args.output, W, H, fps / stride)

    half = args.device not in (None, "cpu")    # FP16 only on GPU
    show = args.show
    memory: list[list] = []  # [box, frames_left]
    faces = processed = 0
    done = False
    try:
        with tqdm(total=n_out, unit="f") as bar:
            while not done:
                batch = []
                while len(batch) < args.batch:
                    f = q.get()
                    if f is None:
                        done = True
                        break
                    batch.append(f)
                if not batch:
                    break

                results = model.predict(batch, imgsz=args.imgsz, conf=args.conf, classes=[0],
                                        device=args.device, half=half, verbose=False)
                for frame, res in zip(batch, results):
                    new = face_boxes(res, args.kpt_conf, args.pad, args.fallback)
                    faces += len(new)
                    memory = [[b, t - 1] for b, t in memory if t > 0] + [[b, args.persist] for b in new]
                    for b, _ in memory:
                        anonymize(frame, b, args.method)
                    writer.write(frame)
                    processed += 1

                    if show:
                        try:
                            cv2.imshow("blur preview (q = quit)", cv2.resize(frame, (W // 2, H // 2)))
                            if cv2.waitKey(1) & 0xFF == ord("q"):
                                done = True
                                break
                        except cv2.error:
                            print("[warn] preview window not supported (opencv headless?) -> continuing without it")
                            show = False
                bar.update(len(batch))
    finally:
        writer.close()
        if show:
            cv2.destroyAllWindows()

    print(f"done: {processed} frames, avg {faces / max(1, processed):.2f} faces/frame")
    print("Check the output for un-blurred faces (far people, bending, mirrors) before sharing.")


if __name__ == "__main__":
    main()
