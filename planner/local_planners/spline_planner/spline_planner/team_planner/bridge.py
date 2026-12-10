"""Glue between the team_stack ADAM III planner and the original race_stack interfaces.

ROS-free so it can be tested offline. The node (team_planner_node.py) only feeds messages
in and publishes what this class returns.

Original race_stack conventions handled here
  - /global_waypoints: race line at ~0.1 m spacing, last point = first point.
  - /perception/obstacles: s_start / s_end / d_left / d_right in the global waypoint s.
  - /planner/avoidance/otwpnts: the local_planner copies waypoint i onto global index
    round(s_m[0] / 0.1) + i, so the output must sit on consecutive global indices with
    the global s_m values.
  - speed: /global_waypoints_scaled already contains the speed_scaler factor, so the
    planner uses those speeds with speed_scale = 1.0.

The planner works on its own resampled Track (periodic cubic spline of the same race
line). Its arc length differs slightly from the global s_m, so every global waypoint is
mapped once to the Track's s (s_map) and obstacles / output are converted through it.
"""
from types import SimpleNamespace

import numpy as np

from spline_planner.team_planner.adam3_planner import Adam3Planner
from spline_planner.team_planner.track import Track, wrap_angle

# same values as team_stack/config/team_params.yaml (plan.*), except speed_scale
PLAN_DEFAULTS = dict(
    ds=0.2, horizon_time=1.6, horizon_min=6.0, horizon_max=16.0,
    car_width=0.26, car_length=0.58, wall_margin=0.22, obs_margin=0.28, obs_s_pad=0.5,
    w_ref=1.0, w_d1=8.0, w_d2=600.0, v_smooth_ref=4.0, kappa_max=1.1,
    gap_cap=1.0, gap_tie=0.1, side_hysteresis=0.25, decide_pad=0.6, decide_inflate=0.15,
    commit_dist=2.0, commit_time=0.8, speed_scale=1.0, a_lat_max=8.0,
    narrow_width=1.0, gap_weight=10.0, gap_inflate=0.1,
    a_dev_max=5.0, a_dev_plan=7.0, a_brake=7.0, v_min=1.5, reanchor_dist=0.30, w_0=500.0,
    wall_relax=0.4, cut_gain=0.15,
)


class _Obs:
    """Planner view of an f110_msgs/Obstacle (s already converted to the Track's s)."""

    def __init__(self, oid, s_start, length, d_lo, d_hi):
        self.id = oid
        self.s_start = s_start
        self.s_lo = 0.0
        self.s_hi = length
        self.d_lo, self.d_hi = d_lo, d_hi


class TeamPlannerBridge:
    def __init__(self, gb_wpnts, params=None, trajectory='qp'):
        """gb_wpnts: list of objects/dicts with s_m, x_m, y_m, vx_mps, d_left, d_right."""
        g = lambda w, k: (w[k] if isinstance(w, dict) else getattr(w, k))
        w = list(gb_wpnts)
        if np.hypot(g(w[-1], 'x_m') - g(w[0], 'x_m'), g(w[-1], 'y_m') - g(w[0], 'y_m')) < 1e-3:
            self.gb_len = float(g(w[-1], 's_m'))
            w = w[:-1]
        else:
            self.gb_len = None
        arr = lambda k: np.array([g(q, k) for q in w], float)
        self.gb_s = arr('s_m')
        self.n_gb = len(w)
        if self.gb_len is None:
            self.gb_len = float(self.gb_s[-1] + (self.gb_s[-1] - self.gb_s[-2]))
        self.gb_d_left, self.gb_d_right = arr('d_left'), arr('d_right')
        self.track = Track(arr('x_m'), arr('y_m'), arr('vx_mps'), self.gb_d_left,
                           self.gb_d_right)
        # global waypoint j -> Track s (monotonic, unwrapped)
        s_map, _ = self.track.to_frenet(arr('x_m'), arr('y_m'))
        s_map = np.unwrap(s_map, period=self.track.length)
        self.s_map = s_map - s_map[0]
        self.s_map_off = float(s_map[0] % self.track.length)
        p = dict(PLAN_DEFAULTS)
        if params:
            p.update(params)
        p['trajectory'] = trajectory
        self.params = p
        self.planner = Adam3Planner(self.track, p)

    # ------------------------------------------------------------ conversions
    def gb_to_track_s(self, s_gb):
        s_gb = np.mod(np.asarray(s_gb, float), self.gb_len)
        xp = np.r_[self.gb_s, self.gb_len]
        fp = np.r_[self.s_map, self.track.length]
        return np.mod(np.interp(s_gb, xp, fp) + self.s_map_off, self.track.length)

    def set_speed(self, v_scaled):
        """Speeds of /global_waypoints_scaled (same length as /global_waypoints)."""
        v = np.asarray(v_scaled, float)[:self.n_gb]
        ts = np.mod(self.s_map + self.s_map_off, self.track.length)
        order = np.argsort(ts)
        ts, v = ts[order], v[order]
        self.track.vx = np.interp(self.track.s, np.r_[ts - self.track.length, ts, ts + self.track.length],
                                  np.r_[v, v, v])

    # obstacle id matching: the original perception can give the same static obstacle a
    # new id from frame to frame. The planner keeps its chosen passing side per id, so an
    # id change made it decide again close to the obstacle and sometimes flip to the
    # narrow side. Ids are therefore assigned here by position.
    MATCH_S, MATCH_D, KEEP_CYCLES = 0.8, 0.45, 60

    MAX_HALF = 0.4   # cap on remembered half size [m]

    def _stable_id(self, s_c, d_c, used):
        L = self.track.length
        best, best_cost = None, 1e9
        for t in self._tracks:
            if t['id'] in used:
                continue
            ds = abs((s_c - t['s'] + 0.5 * L) % L - 0.5 * L)
            dd = abs(d_c - t['d'])
            if ds < self.MATCH_S and dd < self.MATCH_D and ds + dd < best_cost:
                best, best_cost = t, ds + dd
        if best is None:
            self._next_id += 1
            best = {'id': self._next_id, 's': s_c, 'd': d_c, 'miss': 0}
            self._tracks.append(best)
        else:   # follow slowly, the estimate of a static obstacle jitters
            best['s'] = float(np.mod(best['s'] + 0.3 * ((s_c - best['s'] + 0.5 * L) % L - 0.5 * L), L))
            best['d'] += 0.3 * (d_c - best['d'])
            best['miss'] = 0
        used.add(best['id'])
        return best

    def convert_obstacles(self, obstacles):
        if not hasattr(self, '_tracks'):
            self._tracks, self._next_id = [], 0
        out, used = [], set()
        for o in obstacles:
            g = lambda k: (o[k] if isinstance(o, dict) else getattr(o, k))
            s0 = float(self.gb_to_track_s(g('s_start')))
            s1 = float(self.gb_to_track_s(g('s_end')))
            length = float(np.mod(s1 - s0, self.track.length))
            if length > 3.0:              # s_end before s_start by noise
                length = 0.05
            d_lo, d_hi = sorted((float(g('d_right')), float(g('d_left'))))
            t = self._stable_id(float(np.mod(s0 + 0.5 * length, self.track.length)),
                                0.5 * (d_lo + d_hi), used)
            # the original perception sometimes reports a static obstacle as a point
            # (size 0.01) for a few frames; the path then moved towards it and could not
            # get out again in time (berlin hairpin bag). Keep the largest size seen.
            t['hl'] = min(max(t.get('hl', 0.0), 0.5 * length), self.MAX_HALF)
            t['hd'] = min(max(t.get('hd', 0.0), 0.5 * (d_hi - d_lo)), self.MAX_HALF)
            s0 = float(np.mod(t['s'] - t['hl'], self.track.length))
            out.append(_Obs(t['id'], s0, 2.0 * t['hl'], t['d'] - t['hd'], t['d'] + t['hd']))
        for t in self._tracks:
            if t['id'] not in used:
                t['miss'] += 1
        self._tracks = [t for t in self._tracks if t['miss'] <= self.KEEP_CYCLES]
        return out

    # ------------------------------------------------------------------ plan
    def plan(self, x, y, yaw, v, obstacles):
        """Returns (path dict on the Track grid, list of output waypoints as dicts)."""
        tr = self.track
        s, d = tr.to_frenet(x, y)
        s, d = float(s[0]), float(d[0])
        epsi = float(wrap_angle(yaw - float(tr.interp_angle(s))))
        obs = self.convert_obstacles(obstacles)
        path = self.planner.plan(s, d, epsi, max(v, 0.0), obs)
        return path, self._to_global_grid(s, path)

    def _to_global_grid(self, s_car, path):
        tr = self.track
        n = len(path['d'])
        rel_path = np.mod(np.asarray(path['s']) - s_car, tr.length)
        rel_path[0] = 0.0
        rel_path = np.maximum.accumulate(rel_path)
        rel_end = rel_path[-1]
        # first global index at / just ahead of the car
        ts = np.mod(self.s_map + self.s_map_off, tr.length)
        rel_gb = np.mod(ts - s_car, tr.length)
        rel_gb = np.where(rel_gb > tr.length - 0.5, rel_gb - tr.length, rel_gb)
        j0 = int(np.argmin(np.abs(rel_gb)))
        out = []
        prev_rel = -1e9
        for k in range(self.n_gb):
            j = (j0 + k) % self.n_gb
            r = rel_gb[j] if k == 0 else np.mod(ts[j] - s_car, tr.length)
            if k > 0 and r < prev_rel:      # wrapped once around the track
                break
            if r > rel_end:
                break
            prev_rel = r
            dj = float(np.interp(r, rel_path, path['d']))
            vj = float(np.interp(r, rel_path, path['v']))
            out.append(dict(gb_idx=j, s_m=float(self.gb_s[j]), d_m=dj, s_tr=s_car + r, v=vj))
        if len(out) < 3:
            return []
        s_tr = np.array([w['s_tr'] for w in out])
        dd = np.array([w['d_m'] for w in out])
        xs, ys = tr.to_cart(s_tr, dd)
        dx, dy = np.gradient(xs), np.gradient(ys)
        ddx, ddy = np.gradient(dx), np.gradient(dy)
        psi = np.arctan2(dy, dx)
        kappa = (dx * ddy - dy * ddx) / np.maximum((dx * dx + dy * dy) ** 1.5, 1e-9)
        for i, w in enumerate(out):
            j = w['gb_idx']
            w.update(x_m=float(xs[i]), y_m=float(ys[i]), psi_rad=float(psi[i]),
                     kappa_radpm=float(kappa[i]), vx_mps=w.pop('v'),
                     d_left=float(self.gb_d_left[j] - w['d_m']),
                     d_right=float(self.gb_d_right[j] + w['d_m']))
            w.pop('s_tr')
        return out

    def obstacles_ahead(self, obstacles, s_gb_car, horizon):
        for o in obstacles:
            g = lambda k: (o[k] if isinstance(o, dict) else getattr(o, k))
            gap = (float(g('s_start')) - s_gb_car) % self.gb_len
            if gap < horizon or gap > self.gb_len - 1.0:
                return True
        return False


def as_ns(d):
    return SimpleNamespace(**d)

