"""Score SLAM paths against the laser tracker ground truth.

usage: evaluate.py out.json name=slam_folder [name=slam_folder ...]

The tracker follows a prism on the robot, not the LiDAR, and its mounting offset is
not published. Its clock may also differ from the robot's. Both are fitted once, on the
first (healthy) run, and reused unchanged for the others, so a damaged run cannot hide
its error in them. The raw score, with neither correction, is reported too.
Only x, y, z are scored; the tracker has no heading.
"""
import json
import sys
from pathlib import Path

import numpy as np

from reconstruct import ROOT, load_slam


def align(a, b):
    """Rotation and shift (no scaling) that best move points a onto b."""
    ca, cb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def rmse(e):
    return float(np.sqrt((e ** 2).sum(1).mean()))


def matched(path, gt, dt, max_gap=0.5):
    """SLAM positions, rotations and tracker positions at the same moments."""
    t = gt[:, 0] + dt
    j = np.clip(np.searchsorted(path.t, t), 1, len(path.t) - 1)
    k = (t > path.t[0]) & (t < path.t[-1]) & (path.t[j] - path.t[j - 1] < max_gap)  # skip holes
    T = np.array([path.at(x) for x in t[k]])
    return T[:, :3, 3], T[:, :3, :3], gt[k, 1:4]


def errors(p, R, g, off):
    q = p + R @ off
    Ra, ta = align(q, g)
    return q @ Ra.T + ta - g


def fit_offset(p, R, g):
    off = np.zeros(3)
    for _ in range(60):
        Ra, ta = align(p + R @ off, g)
        off = np.einsum("nji,nj->i", R, (g - ta) @ Ra - p) / len(p)
        off[2] = 0  # height is not observable on flat ground
    return off


def fit_clock(path, gt):
    """Clock difference with the lowest error, coarse then fine. Returns dt, offset, curve."""
    def at(dt):
        p, R, g = matched(path, gt, dt)
        off = fit_offset(p, R, g)
        return rmse(errors(p, R, g, off)), off
    curve = {round(float(d), 2): at(d)[0] for d in np.arange(-1, 1.01, 0.1)}
    mid = min(curve, key=curve.get)
    best = min(np.arange(mid - 0.1, mid + 0.101, 0.02), key=lambda d: at(d)[0])
    return round(float(best), 2), at(best)[1], curve


def score(path, gt, dt, off):
    p, R, g = matched(path, gt, 0.0)
    raw = rmse(errors(p, R, g, np.zeros(3)))
    p, R, g = matched(path, gt, dt)
    e = errors(p, R, g, off)
    d = np.linalg.norm(np.diff(g[::3], axis=0), axis=1).sum()
    return dict(points=len(g), poses=len(path.t), distance_m=round(float(d), 1), rmse_raw_m=round(raw, 3),
                rmse_m=round(rmse(e), 3), max_m=round(float(np.linalg.norm(e, axis=1).max()), 3)), e + g, g


if __name__ == "__main__":
    gt = np.loadtxt(ROOT / "data/gt/door_02.txt")
    runs = {n: load_slam(f)[0] for n, f in (a.split("=") for a in sys.argv[2:])}
    dt, off, curve = fit_clock(next(iter(runs.values())), gt)
    print("clock difference", dt, "s, prism offset", off.round(2).tolist())
    print("error by clock shift", {k: round(v, 3) for k, v in curve.items()})
    rep, lines = {"_fit": dict(clock_s=dt, prism_offset_m=off.round(3).tolist(), curve=curve)}, {}
    for name, path in runs.items():
        rep[name], lines[name], lines[name + "_gt"] = score(path, gt, dt, off)
        print(name, rep[name])
    json.dump(rep, open(sys.argv[1], "w"), indent=1)
    np.savez(Path(sys.argv[1]).with_suffix(".npz"), **lines)
