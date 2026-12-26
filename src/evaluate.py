"""Score SLAM paths against the laser tracker ground truth.

usage: evaluate.py out.json name=slam_folder [name=slam_folder ...]

The tracker follows a prism on the robot, not the LiDAR, and its mounting offset is
not published. Error is reported two ways: with the offset ignored, and with one
constant offset fitted. Only x, y, z are scored; the tracker has no heading.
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


def score(path, gt, max_gap=0.5):
    t = gt[:, 0]
    k = (t > path.t[0]) & (t < path.t[-1])
    j = np.clip(np.searchsorted(path.t, t), 1, len(path.t) - 1)
    k &= (path.t[j] - path.t[j - 1]) < max_gap  # do not score across holes in the path
    T = np.array([path.at(x) for x in t[k]])
    g = gt[k, 1:4]
    p, R = T[:, :3, 3], T[:, :3, :3]
    Ra, ta = align(p, g)
    plain = p @ Ra.T + ta - g
    # Fit a constant prism offset by alternating between it and the alignment.
    off = np.zeros(3)
    for _ in range(200):
        Ra, ta = align(p + R @ off, g)
        want = (g - ta) @ Ra - p                      # offset in the SLAM frame
        off = np.einsum("nji,nj->i", R, want) / len(p)  # averaged in the robot frame
        off[2] = 0  # height is not observable on flat ground
    q = (p + R @ off) @ Ra.T + ta
    e = q - g
    d = np.linalg.norm(np.diff(g[::3], axis=0), axis=1).sum()
    return dict(points=int(k.sum()), poses=len(path.t), distance_m=round(float(d), 1),
                rmse_m=round(rmse(plain), 3), rmse_offset_m=round(rmse(e), 3),
                max_offset_m=round(float(np.linalg.norm(e, axis=1).max()), 3),
                end_error_m=round(float(np.linalg.norm(e[-1])), 3),
                prism_offset_m=off.round(2).tolist()), q, g


if __name__ == "__main__":
    gt = np.loadtxt(ROOT / "data/gt/door_02.txt")
    rep, lines = {}, {}
    for arg in sys.argv[2:]:
        name, folder = arg.split("=")
        rep[name], q, g = score(load_slam(folder)[0], gt)
        lines[name] = q
        lines[name + "_gt"] = g
        print(name, rep[name])
    json.dump(rep, open(sys.argv[1], "w"), indent=1)
    np.savez(Path(sys.argv[1]).with_suffix(".npz"), **lines)
