"""Streamlit tool: draw machine / rack / bench zones on the gym video, per camera view.

Run from repo root:
    streamlit run src/datapipeline/annotation/annotate_machines.py

How to use:
    1. pick a time (sidebar) where the machines are clear
    2. click on the image to add polygon points (>= 3)
    3. fill name + type, press "Add zone"
    4. camera moved? go to that time and press "New segment here",
       then copy zones from an earlier segment or draw new ones
    5. press "Save" (writes configs/zones.json via zones.py)
"""
import copy
import os
import sys

import cv2
import numpy as np
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from zones import ZoneType, fix_segment_ends, load_zones, new_zones_data, save_zones, segment_index_at  # noqa: E402

COLORS = {ZoneType.MACHINE: (0, 200, 0), ZoneType.RACK: (255, 160, 0), ZoneType.BENCH: (200, 0, 200)}  # RGB
DRAW_COLOR = (255, 0, 0)
NEW_NAME = "(new name)"

st.set_page_config(page_title="Annotate machines", layout="wide")
ss = st.session_state


# ---------- video ----------
@st.cache_resource
def open_video(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    info = {
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "w": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "h": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
    }
    info["duration"] = round(info["n_frames"] / info["fps"], 3)
    return cap, info


@st.cache_data(max_entries=20)
def read_frame(path, idx):
    """RGB frame at index idx (cached, so redrawing points does not re-decode)."""
    cap, info = open_video(path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, min(idx, info["n_frames"] - 1))
    ok, frame = cap.read()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None


# ---------- state helpers ----------
def load_state(video, out, info):
    if os.path.exists(out):
        ss.data = load_zones(out)
        ss.msg = ("info", f"loaded {out}: {len(ss.data['segments'])} segments")
        if list(ss.data["frame_size"]) != [info["w"], info["h"]]:
            ss.msg = ("warning", f"frame_size in {out} {ss.data['frame_size']} != video {[info['w'], info['h']]}")
    else:
        ss.data = new_zones_data(video, (info["w"], info["h"]), round(info["fps"], 3), info["duration"])
        ss.msg = ("info", f"new file, will save to {out}")
    ss.loaded_for = (video, out)
    ss.points = []
    ss.last_click = None
    ss.dirty = False
    ss.t = 0.0
    ss.t_slider = 0.0


def seg_idx():
    return segment_index_at(ss.data, ss.t)


def cur_seg():
    return ss.data["segments"][seg_idx()]


def known_names():
    return sorted({z["name"] for s in ss.data["segments"] for z in s["zones"]})


def set_time(t):
    t = float(min(max(t, 0.0), ss.duration - 1.0 / ss.fps))
    ss.t = t
    ss.t_slider = float(min(int(t), int(ss.duration - 1.0 / ss.fps)))


def on_slider():
    ss.t = float(ss.t_slider)


def on_number():
    set_time(ss.t)


def add_click(value, disp_w):
    """Add a point from a click on the displayed image (scaled back to full size)."""
    if value is None or value.get("unix_time") == ss.last_click:
        return False
    ss.last_click = value.get("unix_time")
    scale = ss.frame_w / value["width"] if value.get("width") else ss.frame_w / disp_w
    px = int(min(max(round(value["x"] * scale), 0), ss.frame_w - 1))
    py = int(min(max(round(value["y"] * scale), 0), ss.frame_h - 1))
    ss.points.append([px, py])
    return True


def undo_point():
    if ss.points:
        ss.points.pop()


def clear_points():
    ss.points = []


def add_zone():
    name = ss.name_new.strip() if ss.name_pick == NEW_NAME else ss.name_pick
    if len(ss.points) < 3:
        ss.msg = ("error", "need at least 3 points")
        return
    if not name:
        ss.msg = ("error", "zone name is empty")
        return
    if any(z["name"] == name for z in cur_seg()["zones"]):
        ss.msg = ("error", f"{name!r} already exists in this segment")
        return
    ztype = ZoneType(ss.zone_type)
    cur_seg()["zones"].append({"name": name, "type": ztype.value, "polygon": [list(p) for p in ss.points]})
    ss.points = []
    ss.name_new = ""
    ss.dirty = True
    ss.msg = ("success", f"added {ztype.value} {name!r}")


def delete_zone(i):
    z = cur_seg()["zones"].pop(i)
    ss.dirty = True
    ss.msg = ("success", f"deleted {z['name']!r}")


def new_segment():
    start = round(ss.t, 3)
    if any(abs(s["start_sec"] - start) < 1e-6 for s in ss.data["segments"]):
        ss.msg = ("error", "a segment already starts here")
        return
    ss.data["segments"].append({"start_sec": start, "end_sec": start, "zones": []})
    fix_segment_ends(ss.data)
    ss.points = []
    ss.dirty = True
    ss.msg = ("success", f"new segment at {start:.1f}s (empty) - copy zones or draw new ones")


def copy_zones():
    src = ss.data["segments"][ss.copy_src]
    dst = cur_seg()
    if src is dst:
        ss.msg = ("error", "that is the current segment")
        return
    if dst["zones"] and not ss.copy_replace:
        ss.msg = ("error", "this segment already has zones - tick 'replace existing zones' first")
        return
    dst["zones"] = copy.deepcopy(src["zones"])
    ss.dirty = True
    ss.msg = ("success", f"copied {len(dst['zones'])} zones from segment {ss.copy_src}")


def delete_segment():
    i = seg_idx()
    if i == 0:
        ss.msg = ("error", "cannot delete the first segment")
        return
    del ss.data["segments"][i]
    fix_segment_ends(ss.data)
    ss.dirty = True
    ss.msg = ("success", f"deleted segment {i} (its time now belongs to segment {i - 1})")


def save():
    try:
        save_zones(ss.data, ss.out)
    except ValueError as e:
        ss.msg = ("error", f"not saved: {e}")
        return
    ss.dirty = False
    ss.msg = ("success", f"saved {ss.out}")


# ---------- drawing ----------
def render(frame, zones, points, disp_w):
    img = frame.copy()
    overlay = img.copy()
    for z in zones:
        cv2.fillPoly(overlay, [np.array(z["polygon"], np.int32)], COLORS[z["type"]])
    img = cv2.addWeighted(overlay, 0.25, img, 0.75, 0)
    for z in zones:
        pts = np.array(z["polygon"], np.int32)
        cv2.polylines(img, [pts], True, COLORS[z["type"]], 3)
        cx, cy = pts.mean(axis=0).astype(int)
        cv2.putText(img, z["name"], (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5)
        cv2.putText(img, z["name"], (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    if points:
        pts = np.array(points, np.int32)
        if len(points) >= 3:  # preview of the closing edge
            cv2.line(img, tuple(points[-1]), tuple(points[0]), DRAW_COLOR, 1)
        cv2.polylines(img, [pts], False, DRAW_COLOR, 3)
        for p in points:
            cv2.circle(img, tuple(p), 7, DRAW_COLOR, -1)
    # send a small image to the browser (a full 1080p PNG every click is slow)
    scale = disp_w / img.shape[1]
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


# ---------- page ----------
with st.sidebar:
    st.header("Files")
    video = st.text_input("video", "data/processed/gym_blur_10fps.mp4")
    out = st.text_input("zones file", "configs/zones.json")

opened = open_video(video)
if opened is None:
    st.error(f"cannot open video: {video} (run from repo root?)")
    st.stop()
_, info = opened
ss.fps, ss.duration, ss.frame_w, ss.frame_h, ss.out = info["fps"], info["duration"], info["w"], info["h"], out
if ss.get("loaded_for") != (video, out):
    load_state(video, out, info)

with st.sidebar:
    if st.button("Reload file (discard unsaved)"):
        load_state(video, out, info)
        st.rerun()
    st.header("Time")
    st.caption("buttons: -10 / -1 / +1 / +10 seconds")
    last_t = float(int(ss.duration - 1.0 / ss.fps))
    st.slider("seconds", 0.0, last_t, step=1.0, key="t_slider", on_change=on_slider)
    st.number_input("exact seconds", 0.0, ss.duration, step=0.1, key="t", on_change=on_number, format="%.1f")
    cols = st.columns(4)
    for c, d in zip(cols, (-10, -1, 1, 10)):
        c.button(f"{d:+d}", on_click=set_time, args=(ss.t + d,), use_container_width=True)
    disp_w = st.slider("image width (px)", 640, info["w"], min(1280, info["w"]), step=64)

i = seg_idx()
seg = cur_seg()
st.markdown(
    f"**t = {ss.t:.1f}s** · segment **{i}** of {len(ss.data['segments']) - 1} "
    f"[{seg['start_sec']:.1f} – {seg['end_sec']:.1f}s] · {len(seg['zones'])} zones · "
    f"{len(ss.points)} points" + (" · :red[**unsaved**]" if ss.dirty else "")
)
if ss.get("msg"):
    kind, text = ss.msg
    getattr(st, kind)(text)

frame = read_frame(video, int(round(ss.t * ss.fps)))
if frame is None:
    st.error("could not read this frame")
    st.stop()

left, right = st.columns([3, 1])
with left:
    img = render(frame, seg["zones"], ss.points, disp_w)
    value = streamlit_image_coordinates(img, key="img", image_format="JPEG", jpeg_quality=85, cursor="crosshair")
    if add_click(value, disp_w):
        st.rerun()  # redraw at once so the new point shows

with right:
    st.subheader("New zone")
    b1, b2 = st.columns(2)
    b1.button("Undo point", on_click=undo_point, use_container_width=True)
    b2.button("Clear points", on_click=clear_points, use_container_width=True)
    st.selectbox("name", [NEW_NAME] + known_names(), key="name_pick",
                 help="pick an existing name so the same machine keeps the same name across segments")
    if ss.name_pick == NEW_NAME:
        st.text_input("new name", key="name_new", placeholder="e.g. bench_1")
    st.radio("type", [t.value for t in ZoneType], key="zone_type", horizontal=True)
    st.button("Add zone", on_click=add_zone, type="primary", use_container_width=True,
              disabled=len(ss.points) < 3)

    st.subheader("Zones in this segment")
    if not seg["zones"]:
        st.caption("no zones (= camera moving / ignored)")
    for zi, z in enumerate(seg["zones"]):
        c1, c2 = st.columns([3, 1])
        c1.write(f"{z['name']} · {z['type']}")
        c2.button("✕", key=f"del_{i}_{zi}", on_click=delete_zone, args=(zi,))

    st.subheader("Segments")
    st.button("New segment here", on_click=new_segment, use_container_width=True)
    st.selectbox("copy zones from segment", list(range(len(ss.data["segments"]))), key="copy_src",
                 format_func=lambda k: f"{k}: {ss.data['segments'][k]['start_sec']:.0f}s "
                                       f"({len(ss.data['segments'][k]['zones'])} zones)")
    st.checkbox("replace existing zones", key="copy_replace")
    st.button("Copy zones", on_click=copy_zones, use_container_width=True)
    st.button("Delete this segment", on_click=delete_segment, use_container_width=True, disabled=i == 0)

    st.divider()
    st.button("Save", on_click=save, type="primary", use_container_width=True)

with st.expander("All segments"):
    st.table([{"#": k, "start": s["start_sec"], "end": s["end_sec"],
               "zones": ", ".join(z["name"] for z in s["zones"]) or "-"}
              for k, s in enumerate(ss.data["segments"])])
