"""What bad time sync does to the picture: pixel error and wrong 3D boxes.

usage: sync_effect.py stamps  in.bag stamps.json
       sync_effect.py measure in.bag slam_folder stamps.json pairs.json out.json

The SLAM path says how far the robot moved between the scan and the photo, so the true
pixel of every point is known. A naive program assumes a matched pair is simultaneous.
The distance between those two pixels is the coloring error.
"""
import json
import sys

import numpy as np

import bag
from fusion import REALSENSE as CAM, project
from reconstruct import load_slam, move


def stamps(src, dst):
    out = {"lidar": [], "camera": []}
    for topic, kind, t, raw in bag.read(src, {bag.LIDAR, bag.COLOR}):
        out["lidar" if topic == bag.LIDAR else "camera"].append([bag.stamp(bag.decode(kind, raw)), t])
    json.dump(out, open(dst, "w"))
    print({k: len(v) for k, v in out.items()})


def measure(src, slam, stamp_file, pair_file, dst):
    path, scans = load_slam(slam)
    st, setups = json.load(open(stamp_file)), json.load(open(pair_file))
    by_time = {round(t, 6): p for t, p in scans.items()}
    rep = {}
    for name, s in setups.items():
        gaps, med, bad = [], [], []
        for i, j in s["pairs"]:
            t, tc = st["lidar"][i][0], st["camera"][j][0]
            pts = by_time.get(round(t, 6))
            if pts is None or not (path.t[0] < min(t, tc) and max(t, tc) < path.t[-1]):
                continue
            gaps.append(tc - t)
            pts = pts[:: 10]
            wrong, _, ok = project(pts, CAM)
            right, _, ok2 = project(move(pts, np.linalg.inv(path.at(tc)) @ path.at(t)), CAM)
            k = ok & ok2
            if k.sum() < 20:
                continue
            e = np.linalg.norm(wrong[k] - right[k], axis=1)
            med.append(np.median(e)); bad.append((e > 10).mean())
        g = np.abs(gaps) * 1e3
        q = lambda v, p: round(float(np.percentile(v, p)), 1) if len(v) else None
        rep[name] = dict({k: v for k, v in s.items() if k != "pairs"}, matched=len(s["pairs"]), scored=len(med),
                         gap_ms_median=q(g, 50), gap_ms_p95=q(g, 95), pixel_error_median=q(med, 50),
                         pixel_error_p95=q(med, 95), points_over_10px_pct=round(100 * float(np.mean(bad)), 1) if bad else None)
        print(name, {k: v for k, v in rep[name].items() if k not in ("queue", "stamp", "slop", "every_nth_camera")})
    json.dump(rep, open(dst, "w"), indent=1)


if __name__ == "__main__":
    {"stamps": stamps, "measure": measure}[sys.argv[1]](*sys.argv[2:])
