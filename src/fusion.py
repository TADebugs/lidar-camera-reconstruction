"""Camera and LiDAR fusion: time sync, projection, point coloring, 3D frustum boxes.

Frames: LiDAR is x forward, y left, z up. Camera is x right, y down, z forward.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class Camera:
    K: np.ndarray             # 3x3 lens matrix
    dist: np.ndarray          # distortion k1, k2, p1, p2
    T_lidar_cam: np.ndarray   # 4x4, moves camera points into the LiDAR frame
    width: int
    height: int


# RealSense D435i color camera, from M2DGR calib/calibration_results.txt
REALSENSE = Camera(
    K=np.array([[617.971050917033, 0, 327.710279392468],
                [0, 616.445131524790, 253.976983707814],
                [0, 0, 1]]),
    dist=np.array([0.148000794688248, -0.217835187249065, 0.0, 0.0]),
    T_lidar_cam=np.array([[0, 0, 1, 0.30456],
                          [-1, 0, 0, 0.00065],
                          [0, -1, 0, 0.65376],
                          [0, 0, 0, 1.0]]),
    width=640,
    height=480,
)


def match_nearest(lidar_t, cam_t, slop):
    """Pair each LiDAR stamp with its nearest camera stamp, if within `slop` seconds.

    Returns (lidar index, camera index, gap in seconds) rows. A large slop does not
    fail; it silently accepts bad pairs, so the gap is kept for checking.
    """
    lidar_t, cam_t = np.asarray(lidar_t, float), np.asarray(cam_t, float)
    if len(cam_t) == 0:
        return []
    pairs = []
    for i, t in enumerate(lidar_t):
        j = int(np.searchsorted(cam_t, t))
        near = [k for k in (j - 1, j) if 0 <= k < len(cam_t)]
        best = min(near, key=lambda k: abs(cam_t[k] - t))
        gap = cam_t[best] - t
        if abs(gap) <= slop:
            pairs.append((i, best, float(gap)))
    return pairs


def project(points, cam, min_depth=0.3):
    """Project Nx3 LiDAR points. Returns pixels (Nx2), depth (N), visible mask (N)."""
    T = np.linalg.inv(cam.T_lidar_cam)
    pc = points @ T[:3, :3].T + T[:3, 3]
    depth = pc[:, 2]
    # Drop points far outside the view first: the distortion formula can fold
    # them back into the image.
    x = np.divide(pc[:, 0], depth, out=np.full(len(pc), np.inf), where=depth > min_depth)
    y = np.divide(pc[:, 1], depth, out=np.full(len(pc), np.inf), where=depth > min_depth)
    lim_x = 1.2 * cam.width / (2 * cam.K[0, 0])
    lim_y = 1.2 * cam.height / (2 * cam.K[1, 1])
    ok = (np.abs(x) < lim_x) & (np.abs(y) < lim_y)
    uv = np.full((len(points), 2), -1.0)
    if ok.any():
        px, _ = cv2.projectPoints(pc[ok].astype(np.float64), np.zeros(3), np.zeros(3),
                                  cam.K, cam.dist)
        uv[ok] = px.reshape(-1, 2)
    ok &= (uv[:, 0] >= 0) & (uv[:, 0] < cam.width - 1)
    ok &= (uv[:, 1] >= 0) & (uv[:, 1] < cam.height - 1)
    return uv, depth, ok


def visible_surface(uv, depth, ok, cam, cell=8, margin=0.5):
    """Remove points hidden behind, or right beside, something much nearer.

    The LiDAR sits below the camera, so it sees surfaces the camera cannot. Points
    beside a near edge are dropped too: a few pixels of aiming error would give them
    the near object's color. The allowance grows with distance because flat ground
    covers more depth per pixel far away.
    """
    idx = np.flatnonzero(ok)
    rows, cols = cam.height // cell + 1, cam.width // cell + 1
    r, c = (uv[idx, 1] // cell).astype(int), (uv[idx, 0] // cell).astype(int)
    nearest = np.full(rows * cols, 1e6)
    np.minimum.at(nearest, r * cols + c, depth[idx])
    nearest = cv2.erode(nearest.reshape(rows, cols), np.ones((3, 3)), borderValue=1e6)
    out = np.zeros_like(ok)
    out[idx] = depth[idx] <= nearest[r, c] + margin + 0.02 * depth[idx] ** 2
    return out


def colorize(points, image_bgr, cam):
    """Return (points, RGB colors) for the points the camera can really see."""
    uv, depth, ok = project(points, cam)
    ok = visible_surface(uv, depth, ok, cam)
    px = np.round(uv[ok]).astype(int)
    return points[ok], image_bgr[px[:, 1], px[:, 0], ::-1]


def frustum_box(points, uv, depth, ok, box, shrink=0.15, bin_m=0.4, min_points=6):
    """Turn a 2D box (x1, y1, x2, y2) into a 3D box using the LiDAR points inside it.

    A frustum also holds background points. The box is shrunk to avoid its edges,
    then the nearest well-filled depth range is taken as the object.
    Returns dict(center, size, distance, points) or None.
    """
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) * shrink, (y2 - y1) * shrink
    inside = (ok & (uv[:, 0] > x1 + dx) & (uv[:, 0] < x2 - dx)
              & (uv[:, 1] > y1 + dy) & (uv[:, 1] < y2 - dy))
    d = depth[inside]
    if len(d) < min_points:
        return None
    bins = np.floor((d - d.min()) / bin_m).astype(int)
    counts = np.bincount(bins)
    need = max(min_points / 2, 0.25 * counts.max())
    lo = hi = int(np.flatnonzero(counts >= need)[0])
    while hi + 1 < len(counts) and counts[hi + 1] >= need:
        hi += 1
    obj = points[inside][(bins >= lo) & (bins <= hi)]
    if len(obj) < min_points:
        return None
    low, high = np.percentile(obj, [2, 98], axis=0)
    center = (low + high) / 2
    return dict(center=center, size=high - low,
                distance=float(np.linalg.norm(center[:2])), points=len(obj))
