"""Export the map and the photo matching game for the website.

usage: export_web.py in.bag slam_folder site/public/data
The map is stored in the order the robot saw it, so the site replays the drive by
drawing more or fewer points.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

import bag
from align import edge_points
from fusion import REALSENSE as CAM, match_nearest, project, visible_surface
from reconstruct import ROOT, Detector, load_slam, move
from voxelmap import VoxelMap

ROUNDS, SIDE = 3, 5   # game rounds, photos on each side of the right one


def blur_people(img, dets):
    for _, _, (x1, y1, x2, y2) in dets:
        x1, y1, x2, y2 = (max(0, int(v)) for v in (x1 - 6, y1 - 6, x2 + 6, y2 + 6))
        img[y1:y2, x1:x2] = cv2.GaussianBlur(img[y1:y2, x1:x2], (0, 0), 9)
    return img


def main(src, slam, dst):
    out = Path(dst)
    out.mkdir(parents=True, exist_ok=True)
    path, scans = load_slam(slam)
    photos = []
    for _, kind, _, raw in bag.read(src, {bag.COLOR}):
        m = bag.decode(kind, raw)
        photos.append((bag.stamp(m), m))
    cam_t = np.array([t for t, _ in photos])
    scan_t = np.array([t for t in sorted(scans) if path.t[0] <= t <= path.t[-1]])
    pairs = match_nearest(scan_t, cam_t, 0.05)
    detect = Detector()
    color, gray = VoxelMap(0.1), VoxelMap(0.25)
    frames, thumbs, people = [], [], {}
    t0, next_thumb = scan_t[pairs[0][0]], 0.0
    for i, j, gap in pairs:
        t, pts, img = scan_t[i], scans[scan_t[i]], bag.image(photos[j][1])
        T, dets = path.at(t), detect(img)
        people[i] = len(dets)
        at_cam = move(pts, np.linalg.inv(path.at(t + gap)) @ T)
        uv, d, ok = project(at_cam, CAM)
        vis = visible_surface(uv, d, ok, CAM)
        body = np.zeros(len(pts), bool)
        for _, _, b in dets:
            body |= ok & (uv[:, 0] > b[0]) & (uv[:, 0] < b[2]) & (uv[:, 1] > b[1]) & (uv[:, 1] < b[3])
        near = np.linalg.norm(pts, axis=1) < 26
        seen = vis & near & ~body
        px = np.round(uv[seen]).astype(int)
        color.add(move(pts[seen], T), img[px[:, 1], px[:, 0], ::-1])
        gray.add(move(pts[near & ~vis & ~body], T))
        yaw = float(np.arctan2(T[1, 0], T[0, 0]))
        frames.append([round(float(t - t0), 2), *(round(float(v), 3) for v in T[:3, 3]), round(yaw, 4), len(color), len(gray)])
        if t - t0 >= next_thumb:
            thumbs.append(cv2.resize(blur_people(img.copy(), dets), (320, 240), interpolation=cv2.INTER_AREA))
            next_thumb += 2.0

    # Drop gray cells the camera later colored, and specks seen only once.
    key = lambda p: (np.floor(p / 0.25).astype(np.int64) + (1 << 20)) @ np.array([1 << 42, 1 << 21, 1])
    keep = ~np.isin(key(gray.pos), key(color.pos)) & (gray.seen > 1)
    kept = np.concatenate([[0], np.cumsum(keep)])
    for f in frames:
        f[6] = int(kept[f[6]])
    q = lambda p: np.round(p * 100).astype("<i2").tobytes()  # centimeters
    (out / "color.xyz").write_bytes(q(color.pos))
    (out / "color.rgb").write_bytes(color.rgb.clip(0, 255).astype(np.uint8).tobytes())
    (out / "gray.xyz").write_bytes(q(gray.pos[keep]))
    cols = 8
    thumbs += [np.zeros_like(thumbs[0])] * (-len(thumbs) % cols)
    cv2.imwrite(str(out / "camera.webp"), np.vstack([np.hstack(thumbs[k:k + cols]) for k in range(0, len(thumbs), cols)]),
                [cv2.IMWRITE_WEBP_QUALITY, 62])

    # Game: moments when the robot turns, so a wrong photo is visible, with nobody in view.
    lidar = [round(x[0], 6) for x in json.load(open(ROOT / "results/stamps.json"))["lidar"]]
    ros = json.load(open(ROOT / "results/pairs.json"))
    row = {t: k for k, t in enumerate(lidar)}
    loose, good = dict(ros["loose_slop"]["pairs"]), dict(ros["good"]["pairs"])
    options = []
    for i, j, gap in pairs:
        k = row.get(round(scan_t[i], 6))
        if k not in loose or k not in good or not SIDE <= j < len(photos) - SIDE:
            continue
        a, b = path.at(cam_t[j - SIDE]), path.at(cam_t[j + SIDE])
        turn = abs((np.arctan2(b[1, 0], b[0, 0]) - np.arctan2(a[1, 0], a[0, 0]) + np.pi) % (2 * np.pi) - np.pi)
        p = edge_points(scans[scan_t[i]])
        _, _, ok = project(p, CAM)
        crowd = max(people.get(n, 0) for n in range(max(0, i - 6), i + 7))
        steady = np.diff(cam_t[j - SIDE:j + SIDE + 1]).max() < 0.09  # no dropped photos
        fooled = abs(cam_t[loose[k]] - scan_t[i]) > 0.05                # loose ROS got this one wrong
        if ok.sum() > 120 and crowd == 0 and abs(gap) < 0.02 and steady and fooled:
            options.append((turn, i, j, k))
    chosen = []
    for o in sorted(options, reverse=True):
        if all(abs(scan_t[o[1]] - scan_t[c[1]]) > 9 for c in chosen):
            chosen.append(o)
        if len(chosen) == ROUNDS:
            break
    game = []
    for n, (turn, i, j, k) in enumerate(sorted(chosen, key=lambda c: c[1])):
        pts = edge_points(scans[scan_t[i]])
        uv, d, ok = project(pts, CAM)
        lo = j - SIDE
        for m in range(2 * SIDE + 1):
            cv2.imwrite(str(out / f"game{n}_{m:02d}.webp"), bag.image(photos[lo + m][1]), [cv2.IMWRITE_WEBP_QUALITY, 70])
        all_pts = scans[scan_t[i]][::10]
        T, off = path.at(scan_t[i]), []
        w, _, k1 = project(all_pts, CAM)
        for m in range(2 * SIDE + 1):
            r, _, k2 = project(move(all_pts, np.linalg.inv(path.at(cam_t[lo + m])) @ T), CAM)
            e = np.linalg.norm(w - r, axis=1)[k1 & k2]
            off.append(round(float(np.median(e)), 1))
        game.append(dict(second=round(float(scan_t[i] - t0), 1), turn_deg_per_s=round(float(np.degrees(turn) / (cam_t[j + SIDE] - cam_t[j - SIDE])), 1),
                         gap_ms=[round(1e3 * float(cam_t[lo + m] - scan_t[i])) for m in range(2 * SIDE + 1)],
                         off_px=off, best=SIDE, ros_good_ms=round(1e3 * float(cam_t[good[k]] - scan_t[i])),
                         ros_loose_ms=round(1e3 * float(cam_t[loose[k]] - scan_t[i])),
                         points=np.round(uv[ok], 1).ravel().tolist()))
    json.dump(dict(frames=frames, thumb_every=2, thumb_cols=cols, game=game), open(out / "drive.json", "w"), separators=(",", ":"))
    print("color", len(color), "gray", int(keep.sum()), "frames", len(frames), "thumbs", len(thumbs))
    for g in game:
        print({a: b for a, b in g.items() if a != "points"}, "points", len(g["points"]) // 2)


main(*sys.argv[1:])
