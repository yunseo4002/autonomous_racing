"""Single local planner: race line following and obstacle avoidance in one optimisation.

Every cycle a lateral-offset profile d(s) relative to the race line is optimised over a
speed-dependent horizon:

    min  sum w_ref d_i^2 + w_d1 (d_{i+1}-d_i)^2 + w_d2(v) (d_{i+1}-2d_i+d_{i-1})^2
    s.t. d_0 fixed, d_1 softly tied to the start heading     (continuity)
         lb_i <= d_i <= ub_i                                   (track / obstacle corridor)
         |kappa_line + kappa_line^2 d + d''| <= max(kappa_max, |kappa_line|)
                                                               (steering feasibility)
         |kappa_line^2 d + d''| <= a_dev_plan / v_exp_i^2      (evasive lateral accel.)
where v_exp_i = min(current speed, race line speed at i) is the speed the car will have
there without extra braking, so an evasive manoeuvre that is too sharp for that speed is
infeasible and the planner starts it earlier or chooses the other side.

Each obstacle is passed on the side with the wider free gap (the side nearer the race
line when both are wide). The decision is taken once and kept, so the car never dithers
between sides; it changes only if the chosen gap turns out to be impossible. If the QP is
infeasible, the evasive-acceleration limit is dropped first, then the safety margins are
reduced step by step, each time with a lower speed cap, before the planner crawls. With no
obstacle the optimum is d = 0, i.e. the race line itself, so there is no switching between
separate planners (no MUX).

Speed: race line speed x one global factor, limited by the lateral acceleration of the
optimised path (the evasive part gets a lower limit), then a backward braking pass.
Nothing in the planner depends on where on the map the car is.

References:
  M. Werling, J. Ziegler, S. Kammel, S. Thrun, "Optimal trajectory generation for dynamic
  street scenarios in a Frenet frame", ICRA 2010 (Frenet-frame planning).
  A. Heilmeier et al., "Minimum curvature trajectory planning and control for an
  autonomous race car", Vehicle System Dynamics 58(10), 2020 (race line, QP over lateral
  offsets with linearised curvature).
  N. Baumann et al., "ForzaETH Race Stack", J. Field Robotics 2024 (Frenet avoidance
  around tracked obstacles on F1TENTH).
  P. Bender, O. S. Tas, J. Ziegler, C. Stiller, "The combinatorial aspect of motion
  planning: maneuver variants in structured environments", IEEE IV 2015 (fix the passing
  side first, then solve a convex problem).
"""
import numpy as np

from spline_planner.team_planner.qp import solve_box_qp, solve_qp_ineq


class LocalPlanner:
    def __init__(self, track, params=None):
        p = dict(
            ds=0.2,
            horizon_time=1.6,      # [s] horizon = clip(v*time, min, max)
            horizon_min=6.0,
            horizon_max=16.0,
            car_width=0.26,        # physical width 0.2032 m + a little
            car_length=0.58,
            wall_margin=0.22,      # extra clearance to the track bounds
            obs_margin=0.28,       # extra lateral clearance to an obstacle
            obs_s_pad=0.5,         # extra longitudinal clearance before/after obstacle
            w_ref=1.0,
            w_d1=8.0,
            w_d2=600.0,
            v_smooth_ref=4.0,      # [m/s] smoothness weight grows as (v / v_smooth_ref)^2
            kappa_max=1.1,         # [1/m] path curvature the car can follow (1/0.742 m)
            gap_cap=1.0,           # [m] gaps wider than this count as equally good ...
            gap_tie=0.1,           # ... and within this the side nearer the race line wins
            side_hysteresis=0.25,  # [m]
            decide_pad=0.3,        # [m] stretch added on both sides when judging a gap
            decide_inflate=0.15,   # [m] obstacle widened on both sides when judging a gap
            commit_dist=2.0,       # [m] no change of side closer than
            commit_time=0.8,       # [s]   commit_dist + commit_time * v
            speed_scale=1.0,       # one global factor on the race line speed
            a_lat_max=8.0,         # [m/s^2] lateral acceleration allowed beyond the race line's
            a_dev_max=5.0,         # [m/s^2] lateral acceleration for the evasive part (speed)
            a_dev_plan=7.0,        # [m/s^2] same, used as a path constraint at reachable speed
            a_brake=7.0,           # [m/s^2]
            v_min=1.5,
            reanchor_dist=0.30,    # [m] restart the plan from the car beyond this deviation
            w_0=500.0,             # weight of the start heading (soft)
            max_obstacles=6,       # obstacles considered at once in the horizon
            margin_levels=(1.0, 0.6, 0.3),   # margin scaling tried in order
            level_speed=(99.0, 4.0, 2.5),    # speed cap that goes with each level [m/s]
            wall_relax=0.4,        # before shrinking the obstacle margin, shrink the wall margin to this
            cut_gain=0.15,         # [m per 1/m] extra obstacle margin when passing on the outside of a curve
            return_len=2.5,        # [m] room after an obstacle to get back to the race line
            # last resort for tight layouts (e.g. two 45 deg rotated cubes forming a forced
            # chicane): the real obstacle outline (fitted from the lidar) against the car
            # body turned along the path, so a diagonal gap can be used
            squeeze=True,
            sq_car_width=0.31,     # [m] body width of the simulated car (collision box)
            closed_clear=0.05,     # [m] a side narrower than sq_car_width + 2x this is closed
            open_clear=0.20,       # [m] a side narrower than sq_car_width + 2x this is tight:
                                   #     taken only when the other side is tight as well
            open_hyst=0.05,
            open_diff=0.10,        # [m] ... or both tight, the other one wider by more than this
            dec_half_min=0.21,     # [m] for the side choice the obstacle is taken at least this
                                   #     wide each side of its centre (0.30 cube turned 45 deg):
                                   #     a first, partial lidar view must not open a gap that
                                   #     closes when the full outline is seen        # [m] hysteresis on that width once a side is chosen
            sq_margins=(0.15, 0.08, 0.04),   # [m] clearance to the obstacle outline, largest first
            sq_wall=0.06,          # [m] clearance to the track bounds
            sq_kappa=1.25,         # [1/m] curvature limit (steering limit of the car ~1.3)
            sq_speed=1.0,          # [m/s] speed cap
            sq_iters=6,
            sq_center_width=0.6,   # [m] corridor narrower than this: stay in its middle ...
            sq_center_w=200.0,     # ... with this weight
        )
        if params:
            p.update(params)
        self.p = p
        self.track = track
        self.side = {}             # obstacle id -> +1 pass left, -1 pass right
        self.side_lock = {}        # obstacle id -> side fixed by the closed/tight-gap rules
        self.last_d = None
        self.last_s0 = 0.0
        self.sq_prev = None        # (s0, d) of the last squeeze path: warm start
        self.end_s = None          # track s where the last plan ended

    # ------------------------------------------------------------------ helpers
    def _start_state(self, s_car, d_car, epsi):
        p = self.p
        d0, d1 = d_car, d_car + p['ds'] * np.tan(np.clip(epsi, -0.6, 0.6))
        # Temporal consistency: continue the previous plan while the car follows it, so
        # the controller sees (and removes) its own tracking error instead of the plan
        # being re-anchored to the drifting car every cycle.
        if self.last_d is not None:
            k = self.track.ds_signed(s_car, self.last_s0) / p['ds']
            if 0.0 <= k < len(self.last_d) - 2:
                idx = np.arange(len(self.last_d))
                dp0 = np.interp(k, idx, self.last_d)
                dp1 = np.interp(k + 1, idx, self.last_d)
                # beyond reanchor_dist the start moves with the car but stays that far from
                # it on the old plan's side: no jump of the whole path when the tracking
                # error (MPC ~0.2-0.25 m in hairpins) crosses the threshold back and forth
                off = float(np.clip(d_car - dp0, -p['reanchor_dist'], p['reanchor_dist']))
                d0 = d_car - off
                d1 = dp1 + (d0 - dp0)
        return d0, d1

    # ------------------------------------------------------------------ squeeze
    def _squeeze(self, s, s_car, d0, combo, cand, lb0, ub0, k_line, kl, H, g, Kc):
        """Largest clearance (sq_margins, in order) for which the body-aware corridor works."""
        for m in self.p['sq_margins']:
            r = self._squeeze_once(s, s_car, d0, combo, cand, lb0, ub0, k_line, kl, H, g, Kc, m)
            if r is not None:
                return r
        return None

    def _squeeze_once(self, s, s_car, d0, combo, cand, lb0, ub0, k_line, kl, H, g, Kc, margin):
        """Corridor from the obstacle outlines and the car body turned along the path.

        For sample i with centre c_i = (s_i, d_i) and heading psi_i (w.r.t. the track),
        the body is a rectangle; with m = (-sin psi, cos psi) its lateral normal, passing
        an outline point q on the left needs  m.c_i - hw >= m.q + margin  for every q that
        lies along the body (|t.(q - c_i)| <= half length). That is linear in d_i, so the
        QP stays a QP; psi_i and the along-body test come from the previous iterate
        (first iterate: a point car through the outlines).
        """
        p = self.p
        tr = self.track
        n = len(s)
        rel = s - s_car
        hl = 0.5 * p['car_length']
        hw_t = 0.5 * p['sq_car_width']
        polys = []
        for side, (_, ob, _) in zip(combo, cand):
            if getattr(ob, 'poly', None) is None:
                polys.append((side, None, ob))
                continue
            ps, pd = ob.poly
            polys.append((side, np.stack([tr.ds_signed(ps, s_car), pd], 1), ob))
        k_lim = np.maximum(p['sq_kappa'], np.abs(kl))
        A = np.vstack([Kc, -Kc])
        bvec = np.concatenate([-k_lim - kl, -k_lim + kl])
        d_guess = None
        best = None
        start = 0
        if self.sq_prev is not None:
            # warm start from the last squeeze path: without it the iteration could end
            # differently from cycle to cycle and the path flickered between the
            # diagonal gap and the blocked fallback (straight into the obstacle)
            ps0, pdd = self.sq_prev
            k = tr.ds_signed(s_car, ps0) / p['ds']
            idx = np.arange(len(pdd))
            if 0.0 <= k < len(pdd) - 5:
                d_guess = np.interp(k + np.arange(n), idx, pdd, right=0.0)
                start = 1
        for it in range(start, p['sq_iters'] + 1):
            if d_guess is None:
                psi = np.zeros(n)
                hw_i, hl_i = np.zeros(n), np.zeros(n)      # point car
            else:
                psi = np.arctan(np.gradient(d_guess, p['ds']))
                hw_i, hl_i = np.full(n, hw_t), np.full(n, hl)
            c, sn = np.cos(psi), np.sin(psi)
            # walls: the corners of the turned body reach further sideways
            wid = hl_i * np.abs(sn) + hw_i * c
            hw_box = 0.5 * p['car_width']
            lb = np.minimum(lb0 + (wid - hw_box) - (p['wall_margin'] - p['sq_wall']), 0.0)
            ub = np.maximum(ub0 - (wid - hw_box) + (p['wall_margin'] - p['sq_wall']), 0.0)
            dg = d_guess if d_guess is not None else np.zeros(n)
            for side, P, ob in polys:
                if P is None:      # no outline: its box with the smallest box margin
                    need = hw_box + p['obs_margin'] * p['margin_levels'][-1]
                    lo = tr.ds_signed(ob.s_start, s_car)
                    m = (rel >= lo - hl) & (rel <= lo + (ob.s_hi - ob.s_lo) + hl)
                    if side == 1:
                        lb[m] = np.maximum(lb[m], ob.d_hi + need)
                    else:
                        ub[m] = np.minimum(ub[m], ob.d_lo - need)
                    continue
                near = np.nonzero((rel > P[:, 0].min() - 1.0) & (rel < P[:, 0].max() + 1.0))[0]
                for i in near:
                    qs, qd = P[:, 0] - rel[i], P[:, 1] - dg[i]
                    tau = c[i] * qs + sn[i] * qd
                    sel = np.abs(tau) <= hl_i[i] + margin
                    if d_guess is None:
                        sel = np.abs(qs) <= p['ds'] * 0.6
                    if not sel.any():
                        continue
                    lam = -sn[i] * P[sel, 0] + c[i] * P[sel, 1]       # m.q  (relative s)
                    base = sn[i] * rel[i]
                    if side == 1:
                        lb[i] = max(lb[i], (lam.max() + hw_i[i] + margin + base) / c[i])
                    else:
                        ub[i] = min(ub[i], (lam.min() - hw_i[i] - margin + base) / c[i])
            if np.any(lb[2:] > ub[2:]):
                if best is not None or it == 0:
                    return best
                # heading guess still too flat for the gap: steepen it where it conflicts
                bad = np.nonzero(lb > ub)[0]
                mid = 0.5 * (lb + ub)
                dg2 = d_guess.copy()
                dg2[bad] = mid[bad]
                d_guess = np.convolve(np.pad(dg2, 2, mode='edge'), np.ones(5) / 5, 'valid')
                continue
            # keep to the middle of the tight part of the corridor: the plain cost pulls
            # the path to the race line, i.e. onto one obstacle corner after the other
            tight = (ub - lb) < p['sq_center_width']
            tight[:2] = False
            Hc, gc = H.copy(), g.copy()
            mid = 0.5 * (lb + ub)
            Hc[tight, tight] += 2 * p['sq_center_w']
            gc[tight] -= 2 * p['sq_center_w'] * mid[tight]
            lb[0], ub[0] = d0, d0
            lb[1], ub[1] = -1e6, 1e6
            d, ok = solve_qp_ineq(Hc, gc, A, bvec, lb, ub)
            if not ok:
                if best is not None:
                    return best
                # curvature limit not met yet: take the corridor-only solution as the next
                # heading guess (the body constraints get less strict once it is turned)
                d_guess = solve_box_qp(Hc, gc, lb, ub)
                continue
            d_guess = d
            if it >= 1:
                best = (d, lb.copy(), ub.copy())
                self.sq_prev = (s_car, d.copy())
                return best
        return best

    # ------------------------------------------------------------------ main
    def plan(self, s_car, d_car, epsi, v_car, obstacles, forced_sides=None, L_min=0.0):
        """forced_sides: {obstacle id: +1 left / -1 right} decided by an outer planner
        (ADAM III waypoint selection); L_min: horizon long enough for that whole group."""
        p = self.p
        tr = self.track
        L = np.clip(max(v_car, 1.0) * p['horizon_time'], p['horizon_min'], p['horizon_max'])
        L = max(L, L_min)
        # an obstacle that starts inside the horizon is planned to its end and back:
        # a path cut off next to it ended off the race line, and the local planner then
        # joined it to the race line with a jump (the broken green path in RViz)
        for ob in obstacles:
            rel_lo = tr.ds_signed(ob.s_start, s_car)
            if -1.0 < rel_lo < L:
                L = max(L, min(rel_lo + (ob.s_hi - ob.s_lo) + 0.5 * p['car_length']
                               + p['obs_s_pad'] + p['return_len'], p['horizon_max'] + 4.0))
        # the end of the plan never moves back along the track: an obstacle at the edge
        # of the horizon (or a flickering box) switched the length back and forth, and
        # each switch changed the whole QP path (the jumping green path in RViz)
        if self.end_s is not None:
            rem = tr.ds_signed(self.end_s, s_car)
            if 0.0 < rem <= p['horizon_max'] + 4.0:
                L = max(L, rem)
        self.end_s = tr.wrap_s(s_car + L)
        n = int(L / p['ds']) + 1
        s = s_car + np.arange(n) * p['ds']
        hw = 0.5 * p['car_width']
        lb0 = -tr.interp(tr.d_right, s) + hw + p['wall_margin']
        ub0 = tr.interp(tr.d_left, s) - hw - p['wall_margin']
        # a tracking controller cuts corners: keep extra distance to the inner wall
        # (relaxed together with the wall margin, see the levels below)
        k_w = tr.interp(tr.kappa, s)
        cut_u = p['cut_gain'] * np.maximum(k_w, 0.0)
        cut_l = p['cut_gain'] * np.maximum(-k_w, 0.0)
        # the race line was optimised with the car width already, so it must always stay
        # inside the corridor (otherwise apexes close to a wall push the path outwards)
        lb0 = np.minimum(lb0, 0.0)
        ub0 = np.maximum(ub0, 0.0)
        k_line = tr.interp(tr.kappa, s)

        # obstacles inside the horizon, nearest first
        pad = 0.5 * p['car_length'] + p['obs_s_pad']
        cand = []
        for ob in obstacles:
            rel_lo = tr.ds_signed(ob.s_start, s_car)
            rel_hi = rel_lo + (ob.s_hi - ob.s_lo)
            lo, hi = rel_lo - pad, rel_hi + pad
            if hi < 0 or lo > L:
                continue
            i0 = max(int(np.floor(lo / p['ds'])), 0)
            i1 = min(int(np.ceil(hi / p['ds'])), n - 1)
            if i1 >= i0:
                cand.append((rel_lo, ob, slice(i0, i1 + 1)))
        cand.sort(key=lambda c: c[0])

        def taper(rel, ob, seg):
            # 1 along the obstacle and while the car body can still overlap it (half the
            # car length), then down to 0 at the end of the s padding. A hard full-width
            # box over the whole padding made the corridor infeasible where the track
            # narrows just after an obstacle (berlin hairpin), and the fallback then
            # shrank the margin at the obstacle itself to 30 %.
            si = np.arange(seg.start, seg.stop) * p['ds']
            e = np.maximum(np.maximum(rel - si, si - (rel + ob.s_hi - ob.s_lo)), 0.0)
            return 1.0 - np.clip((e - 0.5 * p['car_length']) / max(p['obs_s_pad'], 1e-3), 0.0, 1.0)
        cand = cand[:p['max_obstacles']]

        # QP pieces shared by all side combinations
        w_d2 = p['w_d2'] * max(1.0, (v_car / p['v_smooth_ref']) ** 2)
        D1 = np.diff(np.eye(n), axis=0)
        D2 = np.diff(np.eye(n), n=2, axis=0)
        H = 2 * (np.eye(n) * p['w_ref'] + p['w_d1'] * D1.T @ D1 + w_d2 * D2.T @ D2)
        g = np.zeros(n)
        d0, d1 = self._start_state(s_car, d_car, epsi)
        # curvature of the offset path, linearised:  kappa ~ k + k^2 d + d''
        # for every inner sample, including the first one (only d_0 is fixed), so a sharp
        # kink can never hide at the start of the plan and be carried over cycle to cycle
        Kc = D2 / p['ds'] ** 2
        Kc[:, 1:-1] += np.diag(k_line[1:-1] ** 2)
        kl = k_line[1:-1]
        # the heading of the car (or of the previous plan) is a soft target for d_1
        H[1, 1] += 2 * p['w_0']
        g[1] -= 2 * p['w_0'] * d1
        k_lim = np.maximum(p['kappa_max'], np.abs(kl))
        # evasive part only (without the race line's own curvature), speed dependent
        Kd = Kc.copy()
        # speed the car is expected to have at each sample without extra braking: its
        # current speed, or the (lower) race line speed there. Planning the evasive
        # manoeuvre for this speed makes it start early instead of relying on hard
        # braking while swerving.
        v_exp = np.maximum(np.minimum(v_car, tr.interp(tr.vx, s) * p['speed_scale']), p['v_min'])
        dev_lim = p['a_dev_plan'] / v_exp[1:-1] ** 2
        A = np.vstack([Kc, -Kc, Kd, -Kd])
        bvec = np.concatenate([-k_lim - kl, -k_lim + kl, -dev_lim, -dev_lim])

        # ---- passing side per obstacle: decided once from the free width on each side
        # (wider gap; the side closer to the race line when both are wide) and kept
        # unless that gap becomes impossible even with the smallest margins
        need_full = hw + p['obs_margin']
        extra = int(round(p['decide_pad'] / p['ds']))
        combo = []
        for rel, ob, seg in cand:
            # judge the gaps over a slightly longer stretch than the obstacle itself, so a
            # small growth of the obstacle later does not turn a gap into a dead end
            # (around the obstacle itself: over its whole padded stretch a narrowing of
            # the track a metre further on could decide the side, berlin hairpin exit)
            c0 = int(np.floor(rel / p['ds'])) - extra
            c1 = int(np.ceil((rel + ob.s_hi - ob.s_lo) / p['ds'])) + extra + 1
            wide = slice(min(max(c0, 0), n - 1), min(max(c1, 1), n))
            # ... and assume the obstacle may still turn out a bit wider than seen so far
            gl = float(np.min(ub0[wide])) - (ob.d_hi + p['decide_inflate'] + need_full)
            gr = (ob.d_lo - p['decide_inflate'] - need_full) - float(np.max(lb0[wide]))
            side = self.side.get(ob.id)
            # a side narrower than the car body + 2 x 5 cm is closed (the race manager's
            # own definition of a "forced" obstacle): never pass there while the other side
            # is open, whatever the memory or the outer planner says. The corridor bounds
            # above are clamped to keep the race line inside, which made a closed gap next
            # to a wall look open (berlin hairpin)
            sc = s_car + rel + 0.5 * (ob.s_hi - ob.s_lo)
            hs = max(0.5 * (ob.s_hi - ob.s_lo), p['dec_half_min'])
            core = sc + np.linspace(-hs, hs, 5)
            dc = 0.5 * (ob.d_lo + ob.d_hi)
            hd = max(0.5 * (ob.d_hi - ob.d_lo), p['dec_half_min'])
            fl = float(np.min(tr.interp(tr.d_left, core))) - (dc + hd)
            fr = (dc - hd) + float(np.min(tr.interp(tr.d_right, core)))
            closed_w = p['sq_car_width'] + 2 * p['closed_clear']
            free = {1: fl, -1: fr}
            open_w = p['sq_car_width'] + 2 * p['open_clear']
            lock = self.side_lock.get(ob.id)
            if (fl < closed_w) != (fr < closed_w):
                lock = -1 if fl < closed_w else 1
            else:
                # an open but tight side (car + less than 2 x 20 cm) next to a clearly wider
                # one: take the wider one. The outer planner prefers the side nearer the race line, which
                # in a hairpin is the tight inner gap; with any tracking error the car hit the
                # wall or the obstacle there
                if min(fl, fr) < open_w and abs(fl - fr) > p['open_diff']:
                    want = 1 if fl > fr else -1
                    if lock is None:
                        if side is None or side == want or free[side] < open_w - p['open_hyst']:
                            lock = want
                    elif lock != want and free[lock] < open_w - p['open_hyst'] and \
                            rel > p['commit_dist'] + p['commit_time'] * v_car:
                        lock = want    # far away only: the chosen side turned out tight
            # once fixed, the side is kept while the obstacle is seen: a size flicker of the
            # box around the threshold made the path jump between both sides (berlin hairpin)
            if lock is not None:
                self.side_lock[ob.id] = lock
                combo.append(lock)
                continue
            if forced_sides and ob.id in forced_sides:
                fs = forced_sides[ob.id]
                # the outer planner re-chooses every cycle and flipped between both sides
                # of a hairpin obstacle; keep the side already taken while it stays wide
                if side is not None and fs != side and free[side] >= open_w:
                    fs = side
                combo.append(fs)
                continue
            if side is None:
                wl, wr = min(gl, p['gap_cap']), min(gr, p['gap_cap'])
                if abs(wl - wr) < p['gap_tie']:
                    side = 1 if abs(ob.d_hi + need_full) <= abs(ob.d_lo - need_full) else -1
                else:
                    side = 1 if wl > wr else -1
            else:
                # even close to the obstacle: leave a side that is too narrow for the
                # car's body at all when the other side is open
                core = s_car + rel + np.linspace(0.0, ob.s_hi - ob.s_lo, 5)
                fl = float(np.min(tr.interp(tr.d_left, core))) - ob.d_hi
                fr = ob.d_lo + float(np.min(tr.interp(tr.d_right, core)))
                closed = p["sq_car_width"] + 0.05
                own_f, oth_f = (fl, fr) if side == 1 else (fr, fl)
                if own_f < closed and oth_f >= closed + p["side_hysteresis"]:
                    side = -side
            if side is not None and rel > p['commit_dist'] + p['commit_time'] * v_car and \
                    self.side.get(ob.id) == side:
                # far enough to change the plan calmly; close to the obstacle a change of
                # side is never better than squeezing through with smaller margins
                own, other = (gl, gr) if side == 1 else (gr, gl)
                impossible = -(1.0 - p['margin_levels'][-1]) * (p['obs_margin'] + p['wall_margin'])
                if own < impossible and other > own + p['side_hysteresis']:
                    side = -side
            combo.append(side)

        # ---- solve; relax step by step if infeasible:
        #   evasive-acceleration limit -> smaller margins (each with a lower speed cap)
        # (obstacle margin scale, wall margin scale, evasive-acceleration limit, speed cap)
        # the wall margin is given up first: a controller cutting a corner moves the car
        # away from the outer wall and towards an obstacle on the inside
        levels = [(1.0, 1.0, True, 99.0), (1.0, 1.0, False, p['level_speed'][1]),
                  (1.0, p['wall_relax'], False, p['level_speed'][1])]
        levels += [(sc, sc, False, cap) for sc, cap in zip(p['margin_levels'][1:], p['level_speed'][1:])]
        best = None
        level_cap = 99.0
        squeezed = False
        has_poly = p['squeeze'] and any(getattr(ob, 'poly', None) is not None for _, ob, _ in cand)
        if has_poly and self.sq_prev is not None:
            # in the middle of a squeeze: stay on it until the tight group is passed (a
            # box level found again half way gave a much sharper, faster path)
            r = self._squeeze(s, s_car, d0, combo, cand, lb0, ub0, k_line, kl, H, g, Kc)
            if r is not None:
                best, level_cap, squeezed = r, p['sq_speed'], True
        for scale, wscale, use_dev, cap in (levels if best is None else []):
            need = hw + p['obs_margin'] * scale
            wall = p['wall_margin'] * wscale
            lb = np.minimum(lb0 - (p['wall_margin'] - wall) + cut_l * wscale, 0.0)
            ub = np.maximum(ub0 + (p['wall_margin'] - wall) - cut_u * wscale, 0.0)
            for side, (rel, ob, seg) in zip(combo, cand):
                tp = taper(rel, ob, seg)
                # passing on the outside of a curve (obstacle on the inside): a tracking
                # controller cuts towards the inside, i.e. towards the obstacle
                cut = p['cut_gain'] * np.maximum(-side * k_line[seg], 0.0) * scale
                if side == 1:
                    lb[seg] = np.maximum(lb[seg], ob.d_hi + (need + cut) * tp)
                else:
                    ub[seg] = np.minimum(ub[seg], ob.d_lo - (need + cut) * tp)
            if np.any(lb[2:] > ub[2:]):
                continue
            lb[0], ub[0] = d0, d0
            lb[1], ub[1] = -1e6, 1e6
            Aq, bq = (A, bvec) if use_dev else (A[:2 * len(kl)], bvec[:2 * len(kl)])
            d, ok = solve_qp_ineq(H, g, Aq, bq, lb, ub)
            if ok:
                best = (d, lb, ub)
                level_cap = cap
                break

        if best is None and has_poly:
            r = self._squeeze(s, s_car, d0, combo, cand, lb0, ub0, k_line, kl, H, g, Kc)
            if r is not None:
                best = r
                level_cap = p['sq_speed']
                squeezed = True
        if best is not None and not squeezed:
            self.sq_prev = None
        if not has_poly:
            self.sq_prev = None

        blocked = np.zeros(n, bool)
        if best is None:
            # nothing feasible (gap too narrow or start state outside the corridor):
            # box problem with the smallest margins, crawl
            need = hw + p['obs_margin'] * p['margin_levels'][-1]
            lb, ub = lb0.copy(), ub0.copy()
            for side, (rel, ob, seg) in zip(combo, cand):
                tp = taper(rel, ob, seg)
                if side == 1:
                    lb[seg] = np.maximum(lb[seg], ob.d_hi + need * tp)
                else:
                    ub[seg] = np.minimum(ub[seg], ob.d_lo - need * tp)
                blocked[seg] |= lb[seg] > ub[seg]
            lb[0], ub[0] = d0, d0
            lb[1], ub[1] = -1e6, 1e6
            d = solve_box_qp(H, g, lb, ub)
            if not blocked.any():
                blocked[:] = True     # infeasible curvature: slow down along the horizon
        else:
            d, lb, ub = best
        present = {ob.id for ob in obstacles}
        self.side_lock = {k: sd for k, sd in self.side_lock.items() if k in present}
        self.side = {**{k: sd for k, sd in self.side.items() if k in present},
                     **{ob.id: sd for sd, (_, ob, _) in zip(combo, cand)}}
        self.last_d = d
        self.last_s0 = s_car

        x, y = tr.to_cart(s, d)
        dx, dy = np.gradient(x), np.gradient(y)
        ddx, ddy = np.gradient(dx), np.gradient(dy)
        psi = np.arctan2(dy, dx)
        kappa = (dx * ddy - dy * ddx) / np.maximum((dx * dx + dy * dy) ** 1.5, 1e-9)
        seg_len = np.hypot(dx, dy)

        v_line = tr.interp(tr.vx, s) * p['speed_scale']
        # A deviating path may use at most the lateral acceleration that the race line
        # itself uses at the same place (and at least a_lat_max) ...
        a_allow = np.maximum(p['a_lat_max'], v_line ** 2 * np.abs(k_line))
        v_curv = np.sqrt(a_allow / np.maximum(np.abs(kappa), 1e-3))
        # ... and the extra curvature of an evasive manoeuvre gets its own, lower limit
        v_dev = np.sqrt(p['a_dev_max'] / np.maximum(np.abs(kappa - k_line), 1e-3))
        v = np.minimum(v_line, np.minimum(v_curv, v_dev))
        v = np.minimum(v, level_cap)
        v[blocked] = p['v_min']
        v_floor = min(p['v_min'], p['sq_speed']) if squeezed else p['v_min']
        v = np.maximum(v, v_floor)
        a_br = 0.6 * p['a_brake'] if squeezed else p['a_brake']   # brake early before a squeeze
        for i in range(n - 2, -1, -1):
            v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * a_br * seg_len[i]))
        return dict(s=tr.wrap_s(s), d=d, x=x, y=y, psi=psi, kappa=kappa, v=v,
                    lb=lb, ub=ub, blocked=bool(blocked.any()))

