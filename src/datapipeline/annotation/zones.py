"""Machine zones per camera view (time segment).

The camera sometimes pans, so zones are stored per time segment:
one segment = one camera view. A segment with an empty zone list means
"camera moving / ignore this time range".

File format (JSON):
{
  "video": "data/processed/gym_blur_10fps.mp4",
  "frame_size": [1920, 1080],
  "fps": 9.99,
  "duration_sec": 3631.0,
  "segments": [
    {"start_sec": 0.0, "end_sec": 312.5,
     "zones": [{"name": "bench_1", "type": "machine",  # machine | rack | bench
                "polygon": [[x, y], [x, y], [x, y]]}]}
  ]
}
Times are seconds from the start of the full video (not per block).
Coordinates are pixels in the original frame size.
"""
import json
import os
from enum import Enum

import cv2
import numpy as np



class ZoneType(str, Enum):
    MACHINE = "machine"
    RACK = "rack"
    BENCH = "bench"  # seat / bench


def new_zones_data(video, frame_size, fps, duration_sec):
    """Empty file with one segment covering the whole video."""
    return {
        "video": video,
        "frame_size": list(frame_size),
        "fps": fps,
        "duration_sec": duration_sec,
        "segments": [{"start_sec": 0.0, "end_sec": duration_sec, "zones": []}],
    }


def fix_segment_ends(data):
    """Sort segments and make each end_sec = next start_sec (last = video end)."""
    segs = sorted(data["segments"], key=lambda s: s["start_sec"])
    for i, seg in enumerate(segs):
        seg["end_sec"] = segs[i + 1]["start_sec"] if i + 1 < len(segs) else data["duration_sec"]
    data["segments"] = segs
    return data


def validate(data):
    """Raise ValueError if the file is broken (bad polygon, duplicate name, ...)."""
    if not data.get("segments"):
        raise ValueError("no segments")
    prev_start = -1.0
    for i, seg in enumerate(data["segments"]):
        if seg["start_sec"] <= prev_start:
            raise ValueError(f"segment {i}: start_sec not increasing")
        prev_start = seg["start_sec"]
        names = set()
        for z in seg["zones"]:
            if len(z["polygon"]) < 3:
                raise ValueError(f"segment {i}, zone {z['name']!r}: polygon needs >= 3 points")
            try:
                ZoneType(z["type"])
            except ValueError:
                raise ValueError(f"segment {i}, zone {z['name']!r}: type must be one of "
                                 f"{[t.value for t in ZoneType]}, got {z['type']!r}") from None
            if z["name"] in names:
                raise ValueError(f"segment {i}: duplicate zone name {z['name']!r}")
            names.add(z["name"])


def load_zones(path):
    """Read and check a zones JSON file."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    validate(data)
    return data


def save_zones(data, path):
    """Write atomically (temp file + replace) so a crash never leaves half a file."""
    fix_segment_ends(data)
    validate(data)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def segment_index_at(data, t_sec):
    """Index of the segment that contains t_sec (start <= t < end), or None."""
    for i, seg in enumerate(data["segments"]):
        if seg["start_sec"] <= t_sec < seg["end_sec"]:
            return i
    # t exactly at video end belongs to the last segment
    last = data["segments"][-1]
    if t_sec == last["end_sec"]:
        return len(data["segments"]) - 1
    return None


def zones_at(data, t_sec):
    """Zones active at time t_sec. [] means no zones (camera moving or outside video)."""
    i = segment_index_at(data, t_sec)
    return [] if i is None else data["segments"][i]["zones"]


def point_in_zone(pt, polygon):
    """True if point (x, y) is inside or on the edge of the polygon."""
    contour = np.asarray(polygon, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.pointPolygonTest(contour, (float(pt[0]), float(pt[1])), False) >= 0
