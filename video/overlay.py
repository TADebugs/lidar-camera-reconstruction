"""Clip of the camera view with LiDAR distance drawn on top. usage: overlay.py in.bag slam_folder out.mp4 start seconds [setup]

With a setup name from results/pairs.json, each scan is drawn on the photo ROS paired it with,
as if both were taken at the same moment."""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
import bag
from align import edge_points
from fusion import REALSENSE as CAM, project, visible_surface
from reconstruct import load_slam, move

src, slam, dst, start, dur = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
path, scans = load_slam(slam)
t0 = path.t[0] + start
scan_t = np.array(sorted(scans))
ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1440x1080", "-r", "10" if len(sys.argv) > 6 else "15",
                       "-i", "-", "-c:v", "h264_videotoolbox", "-b:v", "14M", "-pix_fmt", "yuv420p", dst], stdin=subprocess.PIPE)
setup = sys.argv[6] if len(sys.argv) > 6 else None
photos = []
for _, kind, _, raw in bag.read(src, {bag.COLOR}):
    m = bag.decode(kind, raw)
    photos.append((bag.stamp(m), m))
jobs = []  # (photo, points as this setup places them)
if setup:
    lidar = [round(x[0], 6) for x in json.load(open("results/stamps.json"))["lidar"]]
    held, pair = None, dict(json.load(open("results/pairs.json"))[setup]["pairs"])
    for i, t in enumerate(lidar):
        if t0 <= t <= t0 + dur and t in scans:
            held = (photos[pair[i]][1], scans[t]) if i in pair else held
        if t0 <= t <= t0 + dur and held:
            jobs.append(held)
else:
    for t, m in photos:
        if t0 <= t <= t0 + dur:
            i = scan_t[int(np.argmin(abs(scan_t - t)))]
            jobs.append((m, move(scans[i], np.linalg.inv(path.at(t)) @ path.at(i))))
for m, pts in jobs:
    if setup:  # only object outlines, one bright color, zoomed in: a shift is easy to see
        pts = edge_points(pts)
    uv, d, ok = project(pts, CAM)
    if not setup:
        ok &= visible_surface(uv, d, ok, CAM)
    img = bag.image(m)
    k, x0, y0 = (3.6, 120, 110) if setup else (2.25, 0, 0)
    img = img[y0:y0 + int(1080 / k), x0:x0 + int(1440 / k)]
    img = cv2.resize(img, (1440, 1080), interpolation=cv2.INTER_CUBIC)
    if setup:
        img = (img * 0.8).astype(np.uint8)
        col = np.tile((90, 235, 255), (ok.sum(), 1))
    else:  # one hue, bright when near
        a = np.clip(1 - d[ok] / 18, 0.12, 1)[:, None]
        col = (np.array([237, 140, 51]) * a + np.array([255, 255, 255]) * np.clip(a - 0.75, 0, 1)).clip(0, 255)
    for (u, v), c in zip(((uv[ok] - [x0, y0]) * k).astype(int), col):
        cv2.circle(img, (int(u), int(v)), 6 if setup else 3, c.tolist(), -1, cv2.LINE_AA)
    ff.stdin.write(img.tobytes())
ff.stdin.close()
ff.wait()
