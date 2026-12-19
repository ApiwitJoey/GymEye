"""Copy boxes from a labeled frame to the other frames of the same camera view (Label Studio).

The camera is still inside a view, so machines stay in the same place. Label one frame per
view, run this, and the other frames of that view get the same boxes as *predictions*
(pre-annotations). Open them in Label Studio, nudge/delete boxes, press Submit.

Which frame belongs to which view comes from manifest.csv (made by sample_label_frames.py).
Frames are matched by the gym_fNNNNNN.jpg part of the file name, so it works with the
"<random>-gym_f000110.jpg" names Label Studio gives uploaded files.

Run from repo root (token: Label Studio > Account & Settings > Personal Access Token):
    $env:LABEL_STUDIO_TOKEN = "<token>"
    python src/datapipeline/label/copy_view_labels.py --project 1 --dry-run
    python src/datapipeline/label/copy_view_labels.py --project 1

Rules:
  - source = the earliest labeled frame of the view (latest non-cancelled annotation)
  - target = frames of the view with no annotation yet
  - a target that already has a prediction from this script is skipped (use --overwrite to replace)
"""
import argparse
import os
import re
import sys
import uuid

import pandas as pd
import requests

MODEL_VERSION = "copy_view"
NAME_RE = re.compile(r"gym_f\d{6}\.jpg")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--project", type=int, required=True, help="project id (number in the project URL)")
    ap.add_argument("--manifest", default="data/labeling/machines/manifest.csv")
    ap.add_argument("--token", default=os.environ.get("LABEL_STUDIO_TOKEN"),
                    help="Personal Access Token (default: env LABEL_STUDIO_TOKEN)")
    ap.add_argument("--overwrite", action="store_true", help="replace earlier copy_view predictions")
    ap.add_argument("--dry-run", action="store_true", help="show what would be copied, change nothing")
    return ap.parse_args()


class LS:
    """Tiny Label Studio API client (Personal Access Token -> short-lived access token)."""

    def __init__(self, url, token):
        self.url = url.rstrip("/")
        self.token = token
        self.s = requests.Session()
        self._login()

    def _login(self):
        if self.token.count(".") == 2:  # Personal Access Token (JWT) -> exchange for access token
            r = requests.post(f"{self.url}/api/token/refresh", json={"refresh": self.token}, timeout=30)
            if r.status_code != 200:
                sys.exit(f"token refresh failed ({r.status_code}): {r.text[:200]}")
            self.s.headers["Authorization"] = f"Bearer {r.json()['access']}"
        else:  # legacy token
            self.s.headers["Authorization"] = f"Token {self.token}"

    def call(self, method, path, **kw):
        r = self.s.request(method, f"{self.url}{path}", timeout=60, **kw)
        if r.status_code == 401 and self.token.count(".") == 2:  # access token expired (~5 min)
            self._login()
            r = self.s.request(method, f"{self.url}{path}", timeout=60, **kw)
        if r.status_code >= 400:
            detail = "not found (check --project / --url)" if "html" in r.headers.get("content-type", "") else r.text[:300]
            sys.exit(f"{method} {path} failed ({r.status_code}): {detail}")
        return r.json() if r.content else None


def frame_name(task):
    m = NAME_RE.search(str(task["data"].get("image", "")))
    return m.group(0) if m else None


def latest_annotation(task):
    anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
    return max(anns, key=lambda a: a["updated_at"]) if anns else None


def boxes(annotation):
    """Rectangle regions only, with fresh region ids."""
    out = []
    for r in annotation["result"]:
        if r.get("type") != "rectanglelabels":
            continue
        r = {k: v for k, v in r.items() if k in
             ("type", "from_name", "to_name", "original_width", "original_height", "image_rotation", "value")}
        r["id"] = uuid.uuid4().hex[:10]
        out.append(r)
    return out


def main():
    a = parse_args()
    if not a.token:
        sys.exit("no token: set LABEL_STUDIO_TOKEN or pass --token")
    man = pd.read_csv(a.manifest)
    view_of = dict(zip(man.file, man.view))

    ls = LS(a.url, a.token)
    tasks = ls.call("GET", f"/api/projects/{a.project}/export",
                    params={"exportType": "JSON", "download_all_tasks": "true"})
    print(f"project {a.project}: {len(tasks)} tasks")

    by_view, unknown = {}, []
    for t in tasks:
        name = frame_name(t)
        if name not in view_of:
            unknown.append(t["id"])
            continue
        by_view.setdefault(view_of[name], []).append((name, t))
    if unknown:
        print(f"skip {len(unknown)} tasks not in manifest (task ids {unknown[:10]}...)")

    n_new = 0
    for view in sorted(by_view):
        items = sorted(by_view[view])  # by file name = by frame index = by time
        labeled = [(n, t) for n, t in items if latest_annotation(t)]
        if not labeled:
            print(f"view {view}: no labeled frame yet ({len(items)} frames) - label one first")
            continue
        src_name, src = labeled[0]
        result = boxes(latest_annotation(src))
        targets = []
        for name, t in items:
            if latest_annotation(t):
                continue
            # export lists prediction ids only, so ask for the predictions of tasks that have any
            preds = ls.call("GET", "/api/predictions/", params={"task": t["id"]}) if t.get("predictions") else []
            ours = [p for p in preds if p.get("model_version") == MODEL_VERSION]
            if ours and not a.overwrite:
                continue
            targets.append((name, t, ours))
        print(f"view {view}: {len(result)} boxes from {src_name} -> {len(targets)} frames")
        if a.dry_run:
            continue
        for name, t, ours in targets:
            for p in ours:
                ls.call("DELETE", f"/api/predictions/{p['id']}/")
            ls.call("POST", "/api/predictions/",
                    json={"task": t["id"], "result": result, "model_version": MODEL_VERSION, "score": 1.0})
            n_new += 1
    print("dry run - nothing changed" if a.dry_run else f"added predictions to {n_new} tasks")


if __name__ == "__main__":
    main()
