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
| 1 | Machine zones: polygon per machine, per camera view | 🚧 In progress |
| 2 | Occupancy: person detect + track, feet/hip inside zone | ⏳ Planned |
| 3 | Usage time / utilization per machine | ⏳ Planned |
| 4 | Training vs. resting (pose) | ⏳ Planned |
| 5 | Re-racked or left out (dumbbell/plate detection + rack zones) | ⏳ Planned |

## Data
**Source:** [1 HOUR INSIDE A REAL GYM | FIXED CAMERA](https://youtu.be/rayH_WiIAi0)
(YouTube, 1920x1080, 59.94 fps, ~60 min). The video is not stored in this repo.

**Face blur:** before any other use, every face in the video is blurred with YOLO11n-pose finds each person, a face box is built from the nose/eye keypoints, and that box is pixelated. The output is downsampled to ~10 fps (`gym_blur_10fps.mp4`).