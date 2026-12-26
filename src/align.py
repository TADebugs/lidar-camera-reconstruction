"""How well do LiDAR depth edges sit on image edges? Checks calibration and time sync.

usage: align.py in.bag slam_folder out.json [--mb N]
Score is the mean image edge strength under LiDAR edge points. 1.0 means no better than chance.
"""
import argparse
import json

import cv2
import numpy as np

import bag
from fusion import REALSENSE as CAM, match_nearest, project
from reconstruct import load_slam, move, rotation


def edge_points(p):
    """Points where depth jumps between neighbors in the same LiDAR ring (near side only)."""
    r = np.linalg.norm(p, axis=1)
    el = np.round(np.degrees(np.arcsin(p[:, 2] / r)) / 0.33).astype(int)
    order = np.lexsort((np.arctan2(p[:, 1], p[:, 0]), el))
    p, r, el = p[order], r[order], el[order]
    e = np.zeros(len(p), bool)
    e[1:-1] = ((r[:-2] - r[1:-1] > 0.5) & (el[:-2] == el[1:-1])) | ((r[2:] - r[1:-1] > 0.5) & (el[2:] == el[1:-1]))
    return p[e & (r < 20)]


def edge_image(img):
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 1).astype(np.float32)
    m = np.minimum(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)), 200)
    m = cv2.GaussianBlur(m, (0, 0), 1.5)
    return m / m.mean()


def tilt(yaw, pitch, roll):
    a = np.radians([pitch, yaw, roll]) / 2  # camera axes: x pitch, y yaw, z roll
    T = np.eye(4)
    T[:3, :3] = rotation(np.append(a, 1) / np.linalg.norm(np.append(a, 1)))
    return T


def main(a):
    path, scans = load_slam(a.slam)
    cam_t, raw = [], []
    for _, k, _, r in bag.read(a.bag, {bag.COLOR}, int(a.mb * 1e6) if a.mb else None):
        m = bag.decode(k, r); cam_t.append(bag.stamp(m)); raw.append(m)
    ts = np.array([t for t in sorted(scans) if path.t[0] + .5 < t < path.t[-1] - .5])
    pairs = match_nearest(ts, cam_t, 0.05)
    pairs = pairs[:: max(1, len(pairs) // a.n)]
    data = [(edge_image(bag.image(raw[j])), edge_points(scans[ts[i]]), path.at(ts[i]), ts[i] + g) for i, j, g in pairs]
    base = np.linalg.inv(CAM.T_lidar_cam)

    def score(ang=(0, 0, 0), dt=0.0):
        fix = tilt(*ang) @ base
        cam = type(CAM)(CAM.K, CAM.dist, np.linalg.inv(fix), CAM.width, CAM.height)
        s = []
        for e, p, T, tc in data:
            uv, _, ok = project(move(p, np.linalg.inv(path.at(tc + dt)) @ T), cam)
            u = uv[ok].astype(int)
            if len(u) > 20:
                s.append(e[u[:, 1], u[:, 0]].mean())
        return float(np.mean(s))

    dts = np.round(np.arange(-0.3, 0.301, 0.02), 3)
    raw_curve = [score(dt=d) for d in dts]
    best, val, step = np.zeros(3), score(), 0.8
    while step >= 0.1:
        moved = False
        for k in range(3):
            for s in (-step, step):
                c = best.copy(); c[k] += s
                v = score(c)
                if v > val:
                    best, val, moved = c, v, True
        if not moved:
            step /= 2
    curve = [score(best, d) for d in dts]
    rep = dict(images=len(data), score_published=score(), score_refined=val,
               refine_deg=dict(zip(("yaw", "pitch", "roll"), best.round(2).tolist())),
               best_dt_published=float(dts[np.argmax(raw_curve)]), best_dt_refined=float(dts[np.argmax(curve)]),
               dt=dts.tolist(), curve_published=raw_curve, curve_refined=curve)
    json.dump(rep, open(a.out, "w"), indent=1)
    print({k: v for k, v in rep.items() if k not in ("dt", "curve_published", "curve_refined")})
    print("refined curve", dict(zip(dts[::3].tolist(), np.round(curve[::3], 3).tolist())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bag"); ap.add_argument("slam"); ap.add_argument("out")
    ap.add_argument("--mb", type=float); ap.add_argument("-n", type=int, default=80)
    main(ap.parse_args())
