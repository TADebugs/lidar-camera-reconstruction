"""Colored voxel map that grows as scans arrive."""
import numpy as np

_OFF = 1 << 20  # keeps cell numbers positive; 21 bits per axis


class VoxelMap:
    def __init__(self, size=0.1):
        self.size = size
        self.keys = np.empty(0, np.int64)      # sorted
        self.pos = np.empty((0, 3), np.float32)
        self.rgb = np.empty((0, 3), np.float32)
        self.seen = np.empty(0, np.int32)      # scans that hit this voxel
        self.colored = np.empty(0, np.int32)   # scans that gave it a color

    def __len__(self):
        return len(self.keys)

    def add(self, points, rgb=None):
        """Add world points. Without rgb, they add shape but no color."""
        if len(points) == 0:
            return
        c = np.floor(points / self.size).astype(np.int64) + _OFF
        key = (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]
        uniq, inv, n = np.unique(key, return_inverse=True, return_counts=True)
        mean = lambda a: np.column_stack(
            [np.bincount(inv, a[:, k], len(uniq)) / n for k in range(3)]).astype(np.float32)
        pos = mean(points)
        col = mean(rgb.astype(np.float32)) if rgb is not None else np.zeros_like(pos)
        has = int(rgb is not None)

        at = np.searchsorted(self.keys, uniq)
        old = np.zeros(len(uniq), bool)
        inside = at < len(self.keys)
        old[inside] = self.keys[at[inside]] == uniq[inside]

        i = at[old]
        w = self.seen[i, None]
        self.pos[i] = (self.pos[i] * w + pos[old]) / (w + 1)
        self.seen[i] += 1
        if has:
            w = np.minimum(self.colored[i, None], 10)  # recent colors keep some weight
            self.rgb[i] = (self.rgb[i] * w + col[old]) / (w + 1)
            self.colored[i] += 1

        new, j = ~old, at[~old]
        self.keys = np.insert(self.keys, j, uniq[new])
        self.pos = np.insert(self.pos, j, pos[new], axis=0)
        self.rgb = np.insert(self.rgb, j, col[new], axis=0)
        self.seen = np.insert(self.seen, j, 1)
        self.colored = np.insert(self.colored, j, has)
