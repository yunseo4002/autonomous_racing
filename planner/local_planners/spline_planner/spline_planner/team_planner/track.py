"""Closed-loop reference track (race line) with Frenet conversions.

The race line comes from the map folder's global_waypoints.json, made offline from the
map by the race_stack global planner. The map is not Ground Truth under the course rules,
so using it while driving is allowed.
"""
import json

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree


def wrap_angle(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class Track:
    """Race line sampled at a uniform spacing; d is positive to the left of the line."""

    def __init__(self, x, y, vx, d_left, d_right, ds=0.05):
        x, y = np.asarray(x, float), np.asarray(y, float)
        # drop a duplicated closing point if present
        if np.hypot(x[-1] - x[0], y[-1] - y[0]) < 1e-3:
            x, y = x[:-1], y[:-1]
            vx, d_left, d_right = vx[:-1], d_left[:-1], d_right[:-1]
        seg = np.hypot(np.diff(np.r_[x, x[0]]), np.diff(np.r_[y, y[0]]))
        s_raw = np.r_[0.0, np.cumsum(seg)]
        self.length = float(s_raw[-1])

        # resample uniformly on a periodic cubic spline (smooth heading and curvature)
        n = int(np.ceil(self.length / ds))
        self.ds = self.length / n
        self.s = np.arange(n) * self.ds
        sx = CubicSpline(s_raw, np.r_[x, x[0]], bc_type='periodic')
        sy = CubicSpline(s_raw, np.r_[y, y[0]], bc_type='periodic')

        def per(v):
            v = np.asarray(v, float)
            return np.interp(self.s, s_raw, np.r_[v, v[0]])

        self.x, self.y = sx(self.s), sy(self.s)
        self.vx = per(vx)
        self.d_left, self.d_right = per(d_left), per(d_right)
        dx, dy = sx(self.s, 1), sy(self.s, 1)
        ddx, ddy = sx(self.s, 2), sy(self.s, 2)
        self.psi = np.arctan2(dy, dx)
        self.kappa = (dx * ddy - dy * ddx) / np.maximum((dx ** 2 + dy ** 2) ** 1.5, 1e-9)
        self._tree = cKDTree(np.c_[self.x, self.y])

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_wpnts(cls, wpnts, ds=0.05):
        g = lambda k: np.array([w[k] for w in wpnts], float)
        return cls(g('x_m'), g('y_m'), g('vx_mps'), g('d_left'), g('d_right'), ds)

    @classmethod
    def from_json(cls, path, key='global_traj_wpnts_iqp', ds=0.05):
        with open(path, 'r') as f:
            data = json.load(f)
        return cls.from_wpnts(data[key]['wpnts'], ds)

    # ------------------------------------------------------------------ helpers
    def wrap_s(self, s):
        return np.mod(s, self.length)

    def ds_signed(self, s_to, s_from):
        """Shortest signed arc length from s_from to s_to."""
        d = np.mod(s_to - s_from, self.length)
        return np.where(d > self.length / 2, d - self.length, d)

    def interp(self, arr, s):
        s = self.wrap_s(np.asarray(s, float))
        idx = s / self.ds
        i0 = np.floor(idx).astype(int) % len(self.s)
        i1 = (i0 + 1) % len(self.s)
        t = idx - np.floor(idx)
        return arr[i0] * (1 - t) + arr[i1] * t

    def interp_angle(self, s):
        s = self.wrap_s(np.asarray(s, float))
        idx = s / self.ds
        i0 = np.floor(idx).astype(int) % len(self.s)
        i1 = (i0 + 1) % len(self.s)
        t = idx - np.floor(idx)
        return self.psi[i0] + t * wrap_angle(self.psi[i1] - self.psi[i0])

    def to_frenet(self, x, y):
        """Project points onto the race line. Works for scalars and arrays."""
        x = np.atleast_1d(np.asarray(x, float))
        y = np.atleast_1d(np.asarray(y, float))
        _, i = self._tree.query(np.c_[x, y])
        # refine on the two neighbouring segments
        best_s = np.empty_like(x)
        best_d = np.empty_like(x)
        best_e = np.full_like(x, np.inf)
        n = len(self.s)
        for j0 in ((i - 1) % n, i):
            j1 = (j0 + 1) % n
            ax, ay = self.x[j0], self.y[j0]
            bx, by = self.x[j1] - ax, self.y[j1] - ay
            L2 = bx * bx + by * by
            t = np.clip(((x - ax) * bx + (y - ay) * by) / L2, 0.0, 1.0)
            px, py = ax + t * bx, ay + t * by
            e = np.hypot(x - px, y - py)
            cross = bx * (y - ay) - by * (x - ax)
            better = e < best_e
            best_e = np.where(better, e, best_e)
            best_s = np.where(better, self.s[j0] + t * self.ds, best_s)
            best_d = np.where(better, np.sign(cross) * e, best_d)
        return self.wrap_s(best_s), best_d

    def to_cart(self, s, d):
        x0 = self.interp(self.x, s)
        y0 = self.interp(self.y, s)
        psi = self.interp_angle(s)
        return x0 - d * np.sin(psi), y0 + d * np.cos(psi)
