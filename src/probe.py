"""Quick look at a bag: topics, rates, stamp delays, and LiDAR points drawn on images."""
import sys
from collections import defaultdict
import cv2, numpy as np
import bag
from fusion import REALSENSE as CAM, match_nearest, project
path, limit = sys.argv[1], int(float(sys.argv[2]) * 1e6)
kinds, recv, st, keep = {}, defaultdict(list), defaultdict(list), {bag.LIDAR: [], bag.COLOR: []}
for topic, kind, t, raw in bag.read(path, max_bytes=limit):
    kinds[topic] = kind; recv[topic].append(t)
    if topic in (bag.LIDAR, bag.COLOR, bag.IMU):
        m = bag.decode(kind, raw); st[topic].append(bag.stamp(m))
        if topic in keep: keep[topic].append(m)
t0 = min(v[0] for v in recv.values())
for k in sorted(kinds):
    r = recv[k]; hz = (len(r) - 1) / (r[-1] - r[0]) if len(r) > 1 and r[-1] > r[0] else 0
    d = f" receive-stamp {1e3*np.median(np.array(r)-st[k]):.1f} ms" if k in st else ""
    print(f"{k:45s} {kinds[k]:38s} n={len(r):6d} {hz:6.1f} Hz{d}")
print("start", t0, "span", round(max(v[-1] for v in recv.values()) - t0, 1), "s")
L, C = keep[bag.LIDAR], keep[bag.COLOR]
if L and C:
    c = bag.cloud(L[0]); print("cloud fields", c.dtype.names, "points", len(c), "frame", L[0].header.frame_id)
    if "time" in c.dtype.names: print("point time range", c["time"].min(), c["time"].max())
    print("image", bag.image(C[0]).shape)
    pairs = match_nearest(st[bag.LIDAR], st[bag.COLOR], 0.1)
    g = np.abs([p[2] for p in pairs]) * 1e3; print("pairs", len(pairs), "of", len(L), "gap ms median/max", g.round(1).tolist() and (round(float(np.median(g)),1), round(float(g.max()),1)))
    tiles = []
    for i in (len(pairs) // 4, 3 * len(pairs) // 4):
        a, b, _ = pairs[i]; c = bag.cloud(L[a]); p = np.column_stack([c["x"], c["y"], c["z"]]).astype(float)
        img = bag.image(C[b]); uv, d, ok = project(p, CAM)
        col = cv2.applyColorMap((255 * np.clip(1 - d[ok] / 25, 0, 1)).astype(np.uint8), cv2.COLORMAP_TURBO).reshape(-1, 3)
        ov = img.copy()
        for (u, v), q in zip(uv[ok].astype(int), col): cv2.circle(ov, (int(u), int(v)), 1, q.tolist(), -1)
        tiles.append(np.hstack([img, ov]))
    cv2.imwrite("results/probe.jpg", np.vstack(tiles))
