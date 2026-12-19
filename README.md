# GymEye
Real-time computer vision system using gym CCTV to monitor equipment occupancy, active workouts vs. idle camping, and un-racked weights.

## Why
Gyms get crowded at peak hours. Members wait for machines that someone is
"camping" on (sitting, scrolling the phone), and dumbbells/plates get left on
the floor. Staff can't watch every machine. A fixed CCTV camera already sees
all of this, so GymEye tries to turn that footage into answers:
- Which machines are in use right now, and for how long?
- Is the person actually training, or just resting/sitting?
- Did they put the weights back?

## What it does (roadmap)
| Step | Feature | Status |
|---|---|---|
| 0 | Privacy-safe dataset: face blur | ✅ Done |
| 1 | Machine zones: detect each machine per camera view | ✅ Done |
| 2 | Occupancy: person detect + track, feet/hip inside zone | 🚧 In progress |
| 3 | Usage time / utilization per machine | ⏳ Planned |
| 4 | Training vs. resting (pose) | ⏳ Planned |
| 5 | Re-racked or left out (dumbbell/plate detection + rack zones) | ⏳ Planned |

## Data
**Source:** [1 HOUR INSIDE A REAL GYM | FIXED CAMERA](https://youtu.be/rayH_WiIAi0)
(YouTube, 1920x1080, 59.94 fps, ~60 min). The video is not stored in this repo.

**Face blur:** before any other use, every face in the video is blurred with YOLO11n-pose finds each person, a face box is built from the nose/eye keypoints, and that box is pixelated. The output is downsampled to ~10 fps (`gym_blur_10fps.mp4`).

## Step 1: Machine zones
The camera pans and zooms often, so drawing a polygon for each machine by hand
doesn't scale. Instead, GymEye finds the machines itself:

1. **Label** 65 frames from 10 camera views, 6 classes
   (bench_machine, bench_seat, cable, lat_pulldown, seated_row, squat_rack).
2. **Train** an RF-DETR Small detector.
3. **Split the video into static segments**: a new segment starts whenever the camera moves.
4. **Detect every 2 s** in each segment and group boxes of the same machine.
5. **Keep stable machines** (seen in ≥30% of frames) → one zone per machine
   → `configs/zones_auto.json` (53 segments, 24 views).

| Static camera | Camera moving (zones off until it stops) |
| :---: | :---: |
| ![Static camera](./assets/zones_static.webp) | ![Camera moving](./assets/zones_camera_move.webp) |

**Result:** mAP50 0.79 on 13 validation frames.
**Known limits:** bench_seat is weak (AP50 0.43), and the same machine gets a
different name in each view (matching IDs across views comes later).