"""Colored voxel map that grows as scans arrive."""
import numpy as np

_OFF = 1 << 20  # keeps cell numbers positive; 21 bits per axis


class VoxelMap:
    """Voxels are stored in arrival order and never move. Only a sorted index of their
    keys is updated, so a scan costs little more in a big map than in a small one."""

    def __init__(self, size=0.1):
        self.size, self.n = size, 0
        self.keys = np.empty(0, np.int64)     # sorted
        self.slot = np.empty(0, np.int32)     # where each sorted key is stored
        self._data = {"pos": np.empty((1024, 3), np.float32), "rgb": np.empty((1024, 3), np.float32),
                      "seen": np.empty(1024, np.int32),      # scans that hit this voxel
                      "colored": np.empty(1024, np.int32)}   # scans that gave it a color

    def __len__(self):
        return self.n

    def __getattr__(self, name):
        data = self.__dict__.get("_data", {})
        if name in data:
            return data[name][:self.n]
        raise AttributeError(name)

    def _append(self, **new):
        end = self.n + len(new["pos"])
        for k, v in new.items():
            if end > len(self._data[k]):
                old = self._data[k]
                self._data[k] = np.empty((max(end, 2 * len(old)), *old.shape[1:]), old.dtype)
                self._data[k][:self.n] = old[:self.n]
            self._data[k][self.n:end] = v
        self.n = end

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

        i, d = self.slot[at[old]], self._data
        w = d["seen"][i, None]
        d["pos"][i] = (d["pos"][i] * w + pos[old]) / (w + 1)
        d["seen"][i] += 1
        if has:
            w = np.minimum(d["colored"][i, None], 10)  # recent colors keep some weight
            d["rgb"][i] = (d["rgb"][i] * w + col[old]) / (w + 1)
            d["colored"][i] += 1

        new = ~old
        first, count = self.n, int(new.sum())
        self._append(pos=pos[new], rgb=col[new], seen=1, colored=has) if count else None
        self.keys = np.insert(self.keys, at[new], uniq[new])
        self.slot = np.insert(self.slot, at[new], np.arange(first, first + count, dtype=np.int32))
