"""ADAM III path planner, adapted to a race track in Frenet coordinates.

Reference: H. Choi, B. Song, "Path Planning for Static Obstacle Avoidance: ADAM III",
Transactions of KSAE 22(3), pp. 241-249, 2014. doi:10.7467/KSAE.2014.22.3.241

Paper (Sec. 3)                          ->  here
---------------------------------------------------------------------------------------
3.1 maneuver decision: obstacle within   ->  _threats(): box distance from the current
    delta of the trajectory (eq. 1) and       reference path < delta and TTC = R/v <= beta
    TTC = R_w / v <= beta (eq. 2)            (or closer than r_min)
static waypoints (given route)           ->  race line (d = 0), SW = race line point
                                              behind the last threatening obstacle
3.2 layers by distance (eq. 3)           ->  _layers(): obstacles grouped by distance
                                              along the track, window gamma
    dynamic waypoints: middle of a gap   ->  _dynamic_waypoints(): middle of every
    between adjacent obstacles (eq. 4),       gap wider than 2*delta inside a layer, and
    tangent points beside the outermost       beside the outermost obstacles at 1.5*alpha
    obstacles (eq. 5)                         (road boundary = track bounds)
3.3 candidates: cubic Bezier curves      ->  _candidates(): p0 (car, heading psi) ->
    p0..p6 (eq. 6-7), eps = 0.5; extra        dynamic waypoint(s) -> SW, cubic Bezier per
    candidates whose tangent at the           segment, handle length eps*|segment|;
    waypoint points to waypoints of the       tangent at a waypoint points to the next
    next layers with lengths eps_r            node; eps in eps_set (eq. 8-9 idea); one
    (eq. 8-9)                                 waypoint per layer, all combinations
    remove candidates closer than delta  ->  collision check against every obstacle box,
    to an obstacle (eq. 1)                    plus road (track) boundary check
3.4 remove candidates whose direction    ->  heading at eta ahead vs. previous path,
    at eta ahead differs from the old         reject if >= zeta (eq. 10); also reject
    trajectory by >= zeta (eq. 10)            curvature the steering cannot do
    pick min over candidates of the max  ->  same (eq. 11), deviation from the chord
    lateral deviation (eq. 11)                p0 -> SW in the Frenet plane
---------------------------------------------------------------------------------------
Additions for racing: the plan continues the previous plan (so tracking errors stay
visible to the controller), and the speed profile (race line speed, lateral acceleration
of the chosen path, braking pass) is the same as in the QP planner.
The pose estimator of the paper (low-cost GPS heading observer) is replaced by the
particle filter in this stack.
"""
import itertools

import numpy as np

from spline_planner.team_planner.local_planner import LocalPlanner


def p_max_layers(p):
    return int(p.get('max_layers', 4))


def _bezier(P0, P1, P2, P3, n):
    t = np.linspace(0.0, 1.0, n)[:, None]
    return ((1 - t) ** 3) * P0 + 3 * ((1 - t) ** 2) * t * P1 + 3 * (1 - t) * t ** 2 * P2 + t ** 3 * P3


class _Box:
    """Obstacle in the planner's frame: s relative to the car, d absolute."""

    def __init__(self, ob, s_rel):
        self.id = ob.id
        self.s_lo = s_rel
        self.s_hi = s_rel + (ob.s_hi - ob.s_lo)
        self.d_lo, self.d_hi = ob.d_lo, ob.d_hi
        self.s_c = 0.5 * (self.s_lo + self.s_hi)
        self.d_c = 0.5 * (self.d_lo + self.d_hi)
        self.w = self.d_hi - self.d_lo

    def dist(self, s, d, s_pad=0.0):
        es = np.maximum(np.maximum(self.s_lo - s_pad - s, s - self.s_hi - s_pad), 0.0)
        ed = np.maximum(np.maximum(self.d_lo - d, d - self.d_hi), 0.0)
        return np.hypot(es, ed)


class Adam3Planner:
    def __init__(self, track, params=None):
        p = dict(
            ds=0.2,
            horizon_time=1.6, horizon_min=6.0, horizon_max=16.0,
            car_width=0.26, car_length=0.58,
            wall_margin=0.22,
            obs_margin=0.28,       # alpha = car_width/2 + obs_margin (paper: alpha)
            beta=1.6,              # [s] TTC threshold of the maneuver decision (eq. 2)
            r_min=4.0,             # [m] always avoid obstacles closer than this
            gamma=2.0,             # [m] layer window (eq. 3)
            end_factor=1.5,        # tangent waypoint at end_factor*alpha beside (eq. 5)
            eps_set=(0.35, 0.5, 0.7),   # Bezier handle lengths (eq. 7-9)
            sw_after_set=(1.0, 2.0, 3.5),  # [m] static waypoint this far behind the last
                                           #     obstacle (+ v*sw_time); several tried
            wp_pad=0.3,            # [m] waypoint runs alongside obstacle +- this
            sw_time=0.6,           # [s] ... plus v * sw_time
            return_set=(1.5, 3.0, 5.0),   # [m] driving mode: back to the race line within
            return_time=0.8,       # [s] ... plus v * return_time
            eta=1.0, zeta=0.35,    # heading consistency check (eq. 10)
            kappa_max=1.1,
            car_width_true=0.31,   # [m] body width of the simulated car
            squeeze_clear=0.025,   # [m] a side narrower than car_width_true + 2x this is closed
            a_dev_plan=7.0,
            reanchor_dist=0.30,
            seg_samples=30,
            max_layers=4,
            road_tol=0.15,
            narrow_width=1.0,      # [m] free width (obstacle-wall) below which a side is narrow
            gap_weight=10.0,       # cost per metre the narrow side is below narrow_width
            gap_tie=0.15,          # [m] the other side must be at least this much wider
            gap_inflate=0.1,       # [m] obstacle widened on both sides when measuring gaps
            commit_dist=2.0, commit_time=0.8,   # side fixed closer than this         # [m] last resort: accept this much margin violation
            margin_levels=(1.0, 0.6, 0.3),   # clearance alpha relaxed in this order ...
            level_speed=(99.0, 4.0, 2.5),    # ... with these speed caps [m/s]
            # speed profile (same as the QP planner)
            speed_scale=1.0, a_lat_max=8.0, a_dev_max=5.0, a_brake=7.0, v_min=1.5,
        )
        if params:
            p.update({k: v for k, v in params.items() if k in p})
        self.p = p
        self.track = track
        self.last = None            # previous path: (s0_abs, s_rel array, d array)
        self.mode = 'driving'
        self.level_cap = 99.0
        # 'qp': ADAM III picks the waypoints / passing sides of the whole obstacle group,
        # the final trajectory through them is smoothed by the corridor QP.
        # 'bezier': the paper's cubic Bezier candidate itself is the trajectory.
        self.trajectory = (params or {}).get('trajectory', 'qp')
        self.qp = LocalPlanner(track, params)
        self.sides_mem = {}
        self.sticky = set()      # obstacles that stay threats until passed

    # ------------------------------------------------------------------ helpers
    def _prev_d(self, s_car):
        """Previous plan's d and slope at the car's s (None if not usable)."""
        if self.last is None:
            return None
        s0, sr, dr = self.last
        k = self.track.ds_signed(s_car, s0)
        if k < 0 or k > sr[-1] - 0.5:
            return None
        d = np.interp(k, sr, dr)
        slope = (np.interp(k + 0.2, sr, dr) - d) / 0.2
        return d, slope

    def _bounds(self, s_rel, s_car, scale=1.0):
        tr, p = self.track, self.p
        hw = 0.5 * p['car_width']
        s_abs = s_car + s_rel
        lb = -tr.interp(tr.d_right, s_abs) + hw + p['wall_margin'] * scale
        ub = tr.interp(tr.d_left, s_abs) - hw - p['wall_margin'] * scale
        return np.minimum(lb, 0.0), np.maximum(ub, 0.0)

    def _threats(self, boxes, ref_s, ref_d, v):
        """Eq. (1)-(2): obstacles near the reference path and close in time."""
        alpha = 0.5 * self.p['car_width'] + self.p['obs_margin']
        out = []
        for b in boxes:
            if b.s_hi < 0:
                continue
            near_path = np.min(b.dist(ref_s, ref_d, 0.5 * self.p['car_length'])) <= alpha
            ttc_ok = b.s_lo <= max(self.p['beta'] * v, self.p['r_min'])
            # once an obstacle is a threat it stays one until it is passed: otherwise the
            # avoidance path itself clears it (near_path false) and the mode flickered
            # between avoidance and driving every cycle, moving the path by ~15 cm
            if (near_path and ttc_ok) or b.id in self.sticky:
                out.append(b)
        self.sticky = {b.id for b in out}
        return out

    def _layers(self, boxes):
        """Eq. (3): group obstacles by distance along the track (window gamma)."""
        layers = []
        rest = sorted(boxes, key=lambda b: b.s_lo)
        while rest and len(layers) < p_max_layers(self.p):
            r0 = rest[0].s_lo
            layer = [b for b in rest if b.s_lo <= r0 + self.p['gamma']]
            rest = [b for b in rest if b.s_lo > r0 + self.p['gamma']]
            layers.append(layer)
        if rest:                       # the last layer takes everything farther away
            layers[-1].extend(rest)
        return layers

    def _dynamic_waypoints(self, layer, s_car, scale=1.0):
        """Eq. (4)-(5): gap middles and tangent points beside the outer obstacles."""
        p = self.p
        alpha = 0.5 * p['car_width'] + p['obs_margin'] * scale
        obs = sorted(layer, key=lambda b: b.d_c)
        pad = 0.5 * p['car_length'] + p['wp_pad']
        s_in = min(b.s_lo for b in obs) - pad
        s_out = max(b.s_hi for b in obs) + pad
        # road boundary over the whole stretch the car runs alongside the obstacles
        lb, ub = self._bounds(np.linspace(s_in, s_out, 8), s_car, scale)
        lo_wall, hi_wall = float(np.max(lb)), float(np.min(ub))
        wps = []
        for a, b in zip(obs[:-1], obs[1:]):              # gap between neighbours (eq. 4)
            if b.d_lo - a.d_hi > 2 * alpha:
                wps.append((s_in, s_out, 0.5 * (a.d_hi + b.d_lo)))
        right, left = obs[0], obs[-1]
        d_r = right.d_lo - p['end_factor'] * alpha         # beside the rightmost (eq. 5)
        if right.d_lo - alpha >= lo_wall:
            wps.append((s_in, s_out, max(d_r, lo_wall)))
        d_l = left.d_hi + p['end_factor'] * alpha          # beside the leftmost
        if left.d_hi + alpha <= hi_wall:
            wps.append((s_in, s_out, min(d_l, hi_wall)))
        return wps

    def _chain(self, nodes, head0, eps):
        """Piecewise cubic Bezier through nodes (Frenet plane: x = s_rel, y = d).
        Tangent at p0 = car heading; at every other node parallel to the race line, i.e.
        the car runs alongside an obstacle between the entry and exit node of a dynamic
        waypoint (the paper's tangent-point direction theta_k on a straightened track)."""
        pts = []
        for i in range(len(nodes) - 1):
            a, b = nodes[i], nodes[i + 1]
            L = eps * np.linalg.norm(b - a)
            ha = head0 if i == 0 else 0.0
            c1 = a + L * np.array([np.cos(ha), np.sin(ha)])
            c2 = b - L * np.array([1.0, 0.0])
            seg = _bezier(a, c1, c2, b, self.p['seg_samples'])
            pts.append(seg if i == 0 else seg[1:])
        return np.vstack(pts)

    @staticmethod
    def _nodes(p0, combo, sw):
        nodes = [p0]
        for (s_in, s_out, d) in combo:
            if s_out <= nodes[-1][0] + 0.3:
                continue                    # already passed this waypoint
            nodes.append(np.array([max(s_in, nodes[-1][0] + 0.3), d]))
            nodes.append(np.array([s_out, d]))
        nodes.append(sw)
        return nodes

    def _resample(self, pts, s_grid):
        s = np.maximum.accumulate(pts[:, 0])
        keep = np.r_[True, np.diff(s) > 1e-6]
        d = np.interp(s_grid, s[keep], pts[keep, 1], right=0.0)
        return d

    def _kappa(self, s_rel, d, s_car):
        x, y = self.track.to_cart(s_car + s_rel, d)
        dx, dy = np.gradient(x), np.gradient(y)
        ddx, ddy = np.gradient(dx), np.gradient(dy)
        k = (dx * ddy - dy * ddx) / np.maximum((dx * dx + dy * dy) ** 1.5, 1e-9)
        return x, y, np.arctan2(dy, dx), k, np.hypot(dx, dy)

    def _gaps(self, threats, s_car):
        """Free width between each obstacle and the walls (left, right), measured over
        the stretch the car runs alongside it, without safety margins."""
        p = self.p
        hw = 0.5 * p['car_width']
        out = {}
        for b in threats:
            ss = np.linspace(b.s_lo - 0.5 * p['car_length'], b.s_hi + 0.5 * p['car_length'], 8)
            lb, ub = self._bounds(ss, s_car, 0.0)
            # _bounds subtracts the half car width; add it back to get the wall position
            # the obstacle may still turn out a bit wider than seen so far
            inf = p['gap_inflate']
            out[b.id] = (float(np.min(ub + hw)) - b.d_hi - inf, b.d_lo - inf - float(np.max(lb - hw)))
        return out

    def _select(self, combos, d0, head0, sw_list, s_grid, s_car, v_car, boxes, scale,
                ref_s, ref_d, have_prev, sharp_ok=False, gaps=None):
        """Candidate generation (eq. 6-9), pruning (eq. 1, road, eq. 10, curvature) and
        selection (eq. 11). Returns d on s_grid or None if no candidate survives."""
        p, tr = self.p, self.track
        alpha = 0.5 * p['car_width'] + p['obs_margin'] * scale
        lb, ub = self._bounds(s_grid, s_car, scale)
        k_line = tr.interp(tr.kappa, s_car + s_grid)
        v_exp = np.maximum(np.minimum(v_car, tr.interp(tr.vx, s_car + s_grid)
                                      * p['speed_scale']), p['v_min'])
        k_lim = np.maximum(p['kappa_max'], np.abs(k_line))
        p0 = np.array([0.0, d0])
        m = s_grid > 0.6                     # the car itself may start outside
        best, fallback, road_fb = None, None, None
        for combo, s_sw, eps in itertools.product(combos, sw_list, p['eps_set']):
            sw = np.array([s_sw, 0.0])
            chord = d0 * (1.0 - np.clip(s_grid / s_sw, 0, 1))
            nodes = self._nodes(p0, combo, sw)
            if any(nodes[i + 1][0] <= nodes[i][0] + 0.2 for i in range(len(nodes) - 1)):
                continue
            if True:
                d = self._resample(self._chain(nodes, head0, eps), s_grid)
                # eq. (1): every obstacle at least alpha away (car length as padding)
                if any(np.min(b.dist(s_grid[m], d[m], 0.5 * p['car_length'])) < alpha
                       for b in boxes):
                    continue
                road = float(max(np.max(lb[m] - d[m]), np.max(d[m] - ub[m]), 0.0))
                if road > 1e-3:              # road boundary: keep only as a last resort
                    if road_fb is None or road < road_fb[0]:
                        road_fb = (road, d)
                    continue
                _, _, _, kap, _ = self._kappa(s_grid, d, s_car)
                if not np.all(np.abs(kap[2:-2]) <= k_lim[2:-2] + 0.05):
                    continue                 # steering cannot follow
                dev = float(np.max(np.abs(kap - k_line)[2:-2] - p['a_dev_plan'] / v_exp[2:-2] ** 2))
                cons_ok = True               # eq. (10)
                if have_prev:
                    i = min(int(p['eta'] / p['ds']), len(d) - 2, len(ref_d) - 2)
                    h_new = np.arctan2(d[i + 1] - d[i], p['ds'])
                    h_old = np.arctan2(ref_d[i + 1] - ref_d[i], p['ds'])
                    cons_ok = abs(h_new - h_old) < p['zeta']
                cost = float(np.max(np.abs(d - chord)))      # eq. (11)
                # Normally eq. (11) decides (least deviation from the race line). Only when
                # the chosen side is narrow (obstacle close to a wall) and the other side
                # is wider, the candidate is penalised, so the car goes round the wide side.
                if gaps:
                    for b in boxes:
                        if b.id not in gaps:
                            continue
                        i = int(np.clip(round(b.s_c / p['ds']), 0, len(d) - 1))
                        gl, gr = gaps[b.id]
                        own, other = (gl, gr) if d[i] > b.d_c else (gr, gl)
                        if own < p['narrow_width'] and other > own + p['gap_tie']:
                            cost += p['gap_weight'] * (p['narrow_width'] - own)
                if cons_ok and (dev <= 0.0 or sharp_ok):
                    if best is None or cost < best[0]:
                        best = (cost, d)
                else:
                    viol = max(dev, 0.0) + (0.0 if cons_ok else 0.5)
                    if fallback is None or (viol, cost) < fallback[:2]:
                        fallback = (viol, cost, d)
        if best is not None:
            return best[1]
        if fallback is not None:
            return fallback[2]               # collision-free but sharp: speed cap slows
        if road_fb is not None and road_fb[0] < p['road_tol']:
            return road_fb[1]                # slightly outside the margin, still clear
        return None

    def _least_bad(self, d0, head0, s_sw, s_grid, s_car, boxes, layers):  # noqa: C901
        """Nothing collision-free even with the smallest margins: take the candidate that
        keeps the largest distance to obstacles and walls (the car crawls)."""
        p = self.p
        best = None
        wps = []
        for lay in layers:
            wps += self._dynamic_waypoints(lay, s_car, 0.0)
        lb, ub = self._bounds(s_grid, s_car, 0.0)
        m = s_grid > 0.6
        for w in [None] + wps:
            nodes = self._nodes(np.array([0.0, d0]), [w] if w else [], np.array([s_sw, 0.0]))
            d = self._resample(self._chain(nodes, head0, 0.5), s_grid)
            clear = min([np.min(b.dist(s_grid[m], d[m], 0.5 * p['car_length'])) for b in boxes]
                        + [np.min(d[m] - lb[m]) + 0.3, np.min(ub[m] - d[m]) + 0.3])
            if best is None or clear > best[0]:
                best = (clear, d)
        return best[1]

    # ------------------------------------------------------------------ main
    def plan(self, s_car, d_car, epsi, v_car, obstacles):
        p, tr = self.p, self.track
        v = max(v_car, 1.0)
        L = float(np.clip(v * p['horizon_time'], p['horizon_min'], p['horizon_max']))
        alpha = 0.5 * p['car_width'] + p['obs_margin']

        # start state: continue the previous plan while the car follows it
        d0, head0 = d_car, float(np.clip(epsi, -0.6, 0.6))
        prev = self._prev_d(s_car)
        if prev is not None:
            # continuous in the car's deviation (see LocalPlanner._start_state)
            off = float(np.clip(d_car - prev[0], -p['reanchor_dist'], p['reanchor_dist']))
            d0 = d_car - off
            if abs(d_car - prev[0]) < p['reanchor_dist']:
                head0 = float(np.arctan(prev[1]))

        boxes = []
        for ob in obstacles:
            rel = tr.ds_signed(ob.s_start, s_car)
            if -1.0 < rel < p['horizon_max'] + 5.0:
                boxes.append(_Box(ob, rel))

        # reference path for the maneuver decision: previous plan, else race line
        ref_s = np.arange(0.0, L + 0.01, p['ds'])
        if self.last is not None and prev is not None:
            s0, sr, dr = self.last
            off = tr.ds_signed(s_car, s0)
            ref_d = np.interp(ref_s + off, sr, dr, right=0.0)
        else:
            ref_d = np.zeros_like(ref_s)
        threats = self._threats(boxes, ref_s, ref_d, v)
        if threats:
            # plan the whole group at once: keep adding obstacles that lie before the
            # point where the car would be back on the race line, so a following
            # obstacle is never discovered only after committing to a path
            group = list(threats)
            while True:
                end = max(b.s_hi for b in group) + max(p['sw_after_set']) + p['sw_time'] * v + p['gamma']
                more = [b for b in boxes if b not in group and b.s_hi > 0 and b.s_lo <= end]
                if not more:
                    break
                group += more
            threats = group
        self.mode = 'avoidance' if threats else 'driving'

        s_grid = np.arange(0.0, L + 0.01, p['ds'])
        blocked = False
        if threats:
            last_hi = max(b.s_hi for b in threats)
            sw_list = [last_hi + a + p['sw_time'] * v for a in p['sw_after_set']]
            L = max(L, max(sw_list) + 1.0)
            s_grid = np.arange(0.0, L + 0.01, p['ds'])
            layers = self._layers(threats)
            gaps = self._gaps(threats, s_car)
            d, level = None, None
            # the paper's alpha (clearance) is relaxed step by step when nothing fits
            for li, scale in enumerate(p['margin_levels']):
                wp_sets = [self._dynamic_waypoints(lay, s_car, scale) for lay in layers]
                # at most 3 waypoints per layer (nearest to the race line) keeps the
                # number of combinations bounded with up to 4 layers
                wp_sets = [sorted([w for w in ws if w[1] > 0.3], key=lambda w: abs(w[2]))[:3]
                           for ws in wp_sets]
                wp_sets = [w for w in wp_sets if w]
                combos = list(itertools.product(*wp_sets)) if wp_sets else []
                combos.append(())                   # direct candidate p0 -> SW
                d = self._select(combos, d0, head0, sw_list, s_grid, s_car, v_car, boxes,
                                 scale, ref_s, ref_d, prev is not None, gaps=gaps)
                if d is not None:
                    level = li
                    break
            if d is None:
                blocked = True
                d = self._least_bad(d0, head0, sw_list[0], s_grid, s_car, boxes, layers)
            self.level_cap = p['level_speed'][level] if level is not None else p['v_min']
        else:
            self.level_cap = 99.0
            if abs(d0) < 0.01 and abs(head0) < 0.02:
                d = np.zeros_like(s_grid)
            else:
                # driving mode: back to the race line (static waypoint); the return
                # distance is chosen so the path stays inside the track
                rets = [min(r + p['return_time'] * v, L - 0.5) for r in p['return_set']]
                d = self._select([()], d0, head0, rets, s_grid, s_car, v_car, boxes,
                                 1.0, ref_s, ref_d, False, sharp_ok=True)
                if d is None:
                    pts = self._chain([np.array([0.0, d0]), np.array([rets[0], 0.0])], head0, 0.5)
                    d = self._resample(pts, s_grid)
        lb, ub = self._bounds(s_grid, s_car)

        if self.trajectory == 'qp':
            sides, L_min = None, 0.0
            if threats and not blocked:
                sides = {}
                for b in threats:
                    i = int(np.clip(round(b.s_c / p['ds']), 0, len(d) - 1))
                    side = 1 if d[i] > b.d_c else -1
                    # once close to an obstacle the passing side is final: a late switch
                    # to a new avoidance path was the most common cause of crashes
                    old = self.sides_mem.get(b.id)
                    if old is not None and b.s_lo < p['commit_dist'] + p['commit_time'] * v:
                        # ... unless the remembered side has turned out to be too narrow
                        # for the car at all (an outline fitted later, or a box that grew)
                        sc = s_car + b.s_c
                        free = {1: float(tr.interp(tr.d_left, sc)) - b.d_hi,
                                -1: b.d_lo + float(tr.interp(tr.d_right, sc))}
                        too_narrow = p['car_width_true'] + 2 * p['squeeze_clear']
                        if not (free[old] < too_narrow <= free[-old]):
                            side = old
                    sides[b.id] = side
                # keep memory of obstacles still seen (a threat can drop out for a cycle)
                present = {o.id for o in obstacles}
                self.sides_mem = {**{k: sd for k, sd in self.sides_mem.items() if k in present}, **sides}
                L_min = float(s_grid[-1])
            out = self.qp.plan(s_car, d_car, epsi, v_car, obstacles, forced_sides=sides,
                               L_min=L_min)
            n = len(out['d'])
            self.last = (s_car, np.arange(n) * self.qp.p['ds'], out['d'])
            return out

        self.last = (s_car, s_grid, d)
        x, y, psi, kappa, seg_len = self._kappa(s_grid, d, s_car)
        s_abs = s_car + s_grid
        k_line = tr.interp(tr.kappa, s_abs)
        v_line = tr.interp(tr.vx, s_abs) * p['speed_scale']
        a_allow = np.maximum(p['a_lat_max'], v_line ** 2 * np.abs(k_line))
        v_prof = np.minimum(v_line, np.sqrt(a_allow / np.maximum(np.abs(kappa), 1e-3)))
        v_prof = np.minimum(v_prof, np.sqrt(p['a_dev_max'] / np.maximum(np.abs(kappa - k_line), 1e-3)))
        v_prof = np.minimum(v_prof, self.level_cap)
        if blocked:
            v_prof[:] = p['v_min']
        for i in range(len(v_prof) - 2, -1, -1):
            v_prof[i] = min(v_prof[i], np.sqrt(v_prof[i + 1] ** 2 + 2 * p['a_brake'] * seg_len[i]))
        v_prof = np.maximum(v_prof, p['v_min'])
        return dict(s=tr.wrap_s(s_abs), d=d, x=x, y=y, psi=psi, kappa=kappa, v=v_prof,
                    lb=lb, ub=ub, blocked=blocked)

