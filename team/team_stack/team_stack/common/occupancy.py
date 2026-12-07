"""Occupancy map loading, distance field and fast ray casting.

Ray casting uses ray marching on a Euclidean distance field (the idea behind the
"RM" method in range_libc). It is JIT-compiled with numba when numba is available
and falls back to vectorised numpy otherwise.

Reference: C. Walsh, S. Karaman, "CDDT: Fast Approximate 2D Ray Casting for Accelerated
Localization", ICRA 2018 (range_libc).
"""
import os

import numpy as np
import yaml
from PIL import Image
from scipy.ndimage import distance_transform_edt

try:
    from numba import njit
    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    HAVE_NUMBA = False


class OccMap:
    def __init__(self, yaml_path, occ_threshold=0.5):
        """occ_threshold: a pixel is a wall if its occupancy probability is at least this.
        0.5 (grey value 128) is the cut f1tenth_gym's scan simulator uses, so the expected
        ranges match the simulated LiDAR also at anti-aliased (grey) wall edges."""
        with open(yaml_path, 'r') as f:
            meta = yaml.safe_load(f)
        img_path = meta['image']
        if not os.path.isabs(img_path):
            img_path = os.path.join(os.path.dirname(yaml_path), img_path)
        img = np.array(Image.open(img_path).convert('L'), dtype=float) / 255.0
        if meta.get('negate', 0):
            img = 1.0 - img
        p_occ = 1.0 - img
        free = p_occ < occ_threshold
        # image row 0 is the top of the map -> flip so that row index grows with y
        free = np.flipud(free)
        self.res = float(meta['resolution'])
        self.ox, self.oy = float(meta['origin'][0]), float(meta['origin'][1])
        self.h, self.w = free.shape
        self.free = free
        # distance (m) from each cell to the nearest non-free cell
        self.edt = (distance_transform_edt(free) * self.res).astype(np.float32)

    def dist_at(self, x, y):
        """Distance to the nearest wall at world points (0 outside the map)."""
        c = np.floor((np.asarray(x) - self.ox) / self.res).astype(int)
        r = np.floor((np.asarray(y) - self.oy) / self.res).astype(int)
        inside = (c >= 0) & (c < self.w) & (r >= 0) & (r < self.h)
        out = np.zeros(np.shape(c), np.float32)
        out[inside] = self.edt[r[inside], c[inside]]
        return out

    def raycast(self, px, py, pth, angles, max_range):
        """Expected ranges for every (pose, beam). px,py,pth: (N,), angles: (B,) -> (N,B)."""
        px = np.ascontiguousarray(px, np.float64)
        py = np.ascontiguousarray(py, np.float64)
        pth = np.ascontiguousarray(pth, np.float64)
        angles = np.ascontiguousarray(angles, np.float64)
        if HAVE_NUMBA:
            return _raycast_numba(self.edt, self.ox, self.oy, self.res, px, py, pth, angles,
                                  float(max_range))
        return _raycast_numpy(self, px, py, pth, angles, max_range)


def _raycast_numpy(m, px, py, pth, angles, max_range):
    th = pth[:, None] + angles[None, :]
    c, s = np.cos(th), np.sin(th)
    t = np.zeros_like(th)
    eps = 0.5 * m.res
    active = np.ones_like(th, bool)
    for _ in range(60):
        d = m.dist_at(px[:, None] + t * c, py[:, None] + t * s)
        hit = d < eps
        active &= ~hit
        t = np.where(active, t + np.maximum(d, eps), t)
        active &= t < max_range
        if not active.any():
            break
    return np.minimum(t, max_range)


if HAVE_NUMBA:
    @njit(cache=True, fastmath=True)
    def _raycast_numba(edt, ox, oy, res, px, py, pth, angles, max_range):
        N = px.shape[0]
        B = angles.shape[0]
        h, w = edt.shape
        out = np.empty((N, B))
        eps = 0.5 * res
        for i in range(N):
            for j in range(B):
                th = pth[i] + angles[j]
                c = np.cos(th)
                s = np.sin(th)
                t = 0.0
                while t < max_range:
                    xx = px[i] + t * c
                    yy = py[i] + t * s
                    col = int((xx - ox) / res)
                    row = int((yy - oy) / res)
                    if col < 0 or col >= w or row < 0 or row >= h:
                        break
                    d = edt[row, col]
                    if d < eps:
                        break
                    t += d if d > eps else eps
                out[i, j] = t if t < max_range else max_range
        return out
