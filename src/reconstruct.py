"""Build the live colored 3D world from a recording and the SLAM path.

usage: reconstruct.py in.bag slam_output_folder out_folder [--mb N] [--video] [--sync NAME]

By default each scan uses its nearest photo, and the small time gap between them is
corrected with the SLAM path. --sync NAME instead uses the pairs that ROS's
ApproximateTimeSynchronizer made in that setup (results/pairs.json) and, like a naive
program, treats every pair as simultaneous.
"""
import argparse
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_typestore

import bag
from fusion import REALSENSE as CAM, colorize, frustum_box, match_nearest, project, visible_surface
from view import ChaseView, box_lines, box_solid, chase_pose, display_colors
from voxelmap import VoxelMap

ROOT = Path(__file__).parents[1]
MOVING = {"person", "bicycle", "car", "motorcycle", "bus", "truck", "dog", "cat"}
COLORS = defaultdict(lambda: (0.98, 0.75, 0.25), person=(0.3, 0.95, 0.75), car=(0.4, 0.7, 1.0))


def rotation(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Path3D:
    """Robot poses over time, with interpolation between them."""

    def __init__(self, t, xyz, quat):
        self.t, self.xyz, self.q = np.asarray(t), np.asarray(xyz), np.asarray(quat, float).copy()
        for i in range(1, len(self.q)):  # q and -q are the same turn; keep neighbors close
            if self.q[i] @ self.q[i - 1] < 0:
                self.q[i] *= -1

    def at(self, t):
        t = np.clip(t, self.t[0], self.t[-1])
        j = int(np.clip(np.searchsorted(self.t, t), 1, len(self.t) - 1))
        a = (t - self.t[j - 1]) / (self.t[j] - self.t[j - 1])
        q = (1 - a) * self.q[j - 1] + a * self.q[j]
        T = np.eye(4)
        T[:3, :3] = rotation(q / np.linalg.norm(q))
        T[:3, 3] = (1 - a) * self.xyz[j - 1] + a * self.xyz[j]
        return T


def load_slam(folder):
    """Return the odometry path and the deskewed scans keyed by stamp."""
    store = get_typestore(Stores.ROS2_JAZZY)
    odom, scans = [], {}
    with Reader(Path(folder) / "odom") as r:
        for c, _, raw in r.messages():
            m = store.deserialize_cdr(raw, c.msgtype)
            t = round(bag.stamp(m), 6)
            if c.topic == "/icp_odom":
                p, q = m.pose.pose.position, m.pose.pose.orientation
                if abs(q.x) + abs(q.y) + abs(q.z) + abs(q.w) > 0:  # all zero means tracking lost
                    odom.append([t, p.x, p.y, p.z, q.x, q.y, q.z, q.w])
            else:
                s = bag.cloud(m)
                scans[t] = np.column_stack([s["x"], s["y"], s["z"]]).astype(float)
    odom = np.array(sorted(odom))
    return Path3D(odom[:, 0], odom[:, 1:4], odom[:, 4:]), scans


def move(points, T):
    return points @ T[:3, :3].T + T[:3, 3]


class Detector:
    def __init__(self):
        import torch
        from ultralytics import YOLO
        (ROOT / "models").mkdir(exist_ok=True)
        self.net = YOLO(ROOT / "models" / "yolo11n.pt")
        self.dev = "mps" if torch.backends.mps.is_available() else "cpu"
        self(np.zeros((480, 640, 3), np.uint8))  # warm up so timings are fair

    def __call__(self, img):
        b = self.net.predict(img, device=self.dev, conf=0.4, verbose=False)[0].boxes
        # Other labels are unreliable here: a bin comes back as "suitcase".
        return [(self.net.names[int(c)], float(p), xy) for c, p, xy in
                zip(b.cls.tolist(), b.conf.tolist(), b.xyxy.cpu().numpy()) if self.net.names[int(c)] in MOVING]


def inset(img, dets):
    out = img.copy()
    for name, p, (x1, y1, x2, y2) in dets:
        col = tuple(int(255 * v) for v in COLORS[name][::-1])
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
        cv2.putText(out, name, (int(x1), max(14, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)
    return out[..., ::-1]


def run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path, scans = load_slam(a.slam)
    cam_t, cam_raw = [], []
    for _, kind, _, raw in bag.read(a.bag, {bag.COLOR}, int(a.mb * 1e6) if a.mb else None):
        m = bag.decode(kind, raw)
        cam_t.append(bag.stamp(m))
        cam_raw.append(m)
    scan_t = np.array([t for t in sorted(scans) if path.t[0] <= t <= path.t[-1]])
    if a.sync:
        lidar_t = [x[0] for x in json.load(open(ROOT / "results/stamps.json"))["lidar"]]
        index = {round(t, 6): i for i, t in enumerate(scan_t)}
        ros = json.load(open(ROOT / "results/pairs.json"))[a.sync]["pairs"]
        pairs = [(index[k], j, 0.0) for i, j in ros if (k := round(lidar_t[i], 6)) in index]
        real_gap = [cam_t[j] - scan_t[i] for i, j, _ in pairs]
    else:
        pairs = match_nearest(scan_t, cam_t, 0.05)
        real_gap = [p[2] for p in pairs]
    detect, vmap = Detector(), VoxelMap(a.voxel)
    view = ChaseView(1920, 1080, a.voxel) if a.video else None
    ff = None
    if a.video:
        ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080",
             "-r", "30", "-i", "-", "-c:v", "h264_videotoolbox", "-b:v", "16M", "-pix_fmt", "yuv420p",
             str(out / "recon.mp4")], stdin=subprocess.PIPE)
    ms, found, trail, eye_t = defaultdict(list), [], [], None
    for n, (i, j, gap) in enumerate(pairs):
        t, pts = scan_t[i], scans[scan_t[i]]
        T = path.at(t)
        c0 = time.perf_counter()
        img = bag.image(cam_raw[j])
        # Where the points were, seen from the robot at the moment the photo was taken.
        # With --sync the gap is taken as zero, so this step corrects nothing.
        rel = np.linalg.inv(path.at(t + gap)) @ T
        at_cam = move(pts, rel)
        c1 = time.perf_counter()
        dets = detect(img)
        c2 = time.perf_counter()
        uv, depth, ok = project(at_cam, CAM)
        vis = visible_surface(uv, depth, ok, CAM)
        moving, boxes = np.zeros(len(pts), bool), []
        for name, p, xy in dets:
            b = frustum_box(at_cam, uv, depth, vis, xy)
            # keep people and vehicles out of the permanent map
            far = np.inf if b is None else b["distance"] + 1.5
            moving |= ok & (uv[:, 0] > xy[0]) & (uv[:, 0] < xy[2]) & (uv[:, 1] > xy[1]) & (uv[:, 1] < xy[3]) & (depth < far)
            if b is not None and b["distance"] < 25:
                boxes.append((name, b))
                found.append(dict(t=float(t), name=name, conf=p, distance=b["distance"], points=b["points"],
                                  center=move(b["center"][None], path.at(t + gap))[0].tolist()))
        c3 = time.perf_counter()
        near = np.linalg.norm(pts, axis=1) < a.range
        seen = vis & ~moving & near
        px = np.round(uv[seen]).astype(int)
        vmap.add(move(pts[near & ~vis & ~moving], T))
        vmap.add(move(pts[seen], T), img[px[:, 1], px[:, 0], ::-1])
        c4 = time.perf_counter()
        for k, v in zip(("decode", "yolo", "fuse", "map"), np.diff([c0, c1, c2, c3, c4])):
            ms[k].append(1e3 * v)
        trail.append(T[:3, 3] - [0, 0, 0.6])
        if a.stills:
            film = any(0 <= t - path.t[0] - x < 0.11 for x in a.stills)
        else:
            film = a.window[0] <= t - path.t[0] <= a.window[1]
        if view and film:
            if a.stills:
                eye_t = None
            shown = display_colors(vmap)
            seg = [box_lines(b["center"], b["size"] + 0.1, path.at(t + gap)) for _, b in boxes]
            col = [np.tile(COLORS[name], (24, 1)) for name, _ in boxes]
            if len(trail) > 1:
                tr = np.repeat(np.array(trail), 2, axis=0)[1:-1]
                seg.append(tr)
                col.append(np.tile((0.35, 0.65, 1.0), (len(tr), 1)))
            small = None if a.no_inset else cv2.resize(inset(img, dets), (560, 420), interpolation=cv2.INTER_AREA)
            nxt = scan_t[pairs[n + 1][0]] if n + 1 < len(pairs) else t + 0.1
            frames = max(1, round((nxt - scan_t[pairs[0][0]]) * 30) - round((t - scan_t[pairs[0][0]]) * 30))
            for f in range(frames):
                now = path.at(t + (nxt - t) * f / frames)
                want = np.array(chase_pose(now))
                eye_t = want if eye_t is None else eye_t + 0.06 * (want - eye_t)  # smooth camera
                s = time.perf_counter()
                fr = view.render(vmap.pos, shown, *eye_t, np.vstack(seg) if seg else None, np.vstack(col) if col else None,
                                 solid=box_solid(np.array([0, 0, -0.25]), np.array([0.8, 0.6, 0.7]), now, (0.95, 0.96, 1.0)), robot=now)
                ms["render"].append(1e3 * (time.perf_counter() - s))
                if small is not None:
                    fr[36:456, 36:596] = small
                ff.stdin.write(fr.tobytes())
                last = fr
            if n % 100 == 0 or a.stills:
                cv2.imwrite(str(out / f"frame_{n:04d}.jpg"), last[..., ::-1])
    if ff:
        ff.stdin.close()
        ff.wait()
    core = np.sum([ms[k] for k in ("decode", "yolo", "fuse", "map")], axis=0)
    rep = dict(scans=len(scan_t), paired=len(pairs), sync=a.sync or "motion corrected", voxels=len(vmap),
               colored_share=float((vmap.colored > 0).mean()),
               gap_ms_median=float(np.median(np.abs(real_gap)) * 1e3),
               ms_per_scan={k: round(float(np.mean(v)), 1) for k, v in ms.items()},
               core_ms_median=round(float(np.median(core)), 1), core_ms_p95=round(float(np.percentile(core, 95)), 1),
               objects={k: sum(f["name"] == k for f in found) for k in {f["name"] for f in found}})
    json.dump(rep, open(out / "report.json", "w"), indent=1)
    json.dump(found, open(out / "objects.json", "w"))
    np.savez_compressed(out / "map.npz", pos=vmap.pos, rgb=vmap.rgb.astype(np.uint8), colored=vmap.colored)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("bag"); ap.add_argument("slam"); ap.add_argument("out")
    ap.add_argument("--mb", type=float); ap.add_argument("--video", action="store_true")
    ap.add_argument("--sync"); ap.add_argument("--no-inset", action="store_true")
    ap.add_argument("--stills", type=float, nargs="+", help="only film these moments, as images")
    ap.add_argument("--window", type=float, nargs=2, default=(0, 1e9), help="only film these seconds")
    ap.add_argument("--voxel", type=float, default=0.08); ap.add_argument("--range", type=float, default=35.0)
    run(ap.parse_args())
