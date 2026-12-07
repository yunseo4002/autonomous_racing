"""Monte Carlo Localization (particle filter) on a known occupancy map.

Inputs while driving: LiDAR scan + wheel/IMU odometry *velocities* only.
The pose part of /state_estimation/odom is the simulator's Ground Truth, so it is
never used. The initial pose is found by spreading particles along the race line
(global localization restricted to the track), so no Ground Truth pose is needed
to start either.

References:
  S. Thrun, W. Burgard, D. Fox, "Probabilistic Robotics", MIT Press 2005 (ch. 4, 5, 6, 8).
  D. Fox, "KLD-Sampling: Adaptive Particle Filters", NIPS 2001 (adaptive particle count idea).
  C. Walsh, S. Karaman, "CDDT", ICRA 2018 (beam model + squash factor used in the MIT PF).
"""
import numpy as np

from team_stack.common.track import wrap_angle


class ParticleFilter:
    def __init__(self, occ_map, params=None):
        p = dict(
            n_particles=1200,        # particles during tracking
            n_init=6000,             # particles for the initial global search
            n_beams=int(72),         # beams used per update
            max_range=12.0,
            laser_offset=0.27,       # lidar ahead of base_link [m]
            sigma_hit=0.10,          # [m]
            z_hit=0.80, z_short=0.02, z_max=0.03, z_rand=0.15,
            lambda_short=0.5,
            squash=1.0 / 2.2,        # inverse "temperature" against correlated beams
            # motion noise: std = a_trans * |dist| + b, rotation std = a_rot * |dth| + c
            a_trans=0.10, b_trans=0.005, a_lat=0.05, a_rot=0.15, b_rot=0.005,
            short_reject=0.35,       # [m] drop beams this much shorter than expected
            slip_model=True,         # estimate v_y from yaw rate when odometry has none
            lr=0.17145, c_beta=0.01782,
        )
        if params:
            p.update(params)
        self.p = p
        self.map = occ_map
        self.rng = np.random.default_rng(0)
        self.x = self.y = self.th = None
        self.w = None
        self.initialized = False
        self.updates = 0

    # ------------------------------------------------------------- init
    def init_on_track(self, track, n=None, heading_std=0.25):
        n = n or self.p['n_init']
        s = self.rng.uniform(0, track.length, n)
        dl = track.interp(track.d_left, s)
        dr = track.interp(track.d_right, s)
        d = self.rng.uniform(-dr * 0.8, dl * 0.8)
        x, y = track.to_cart(s, d)
        th = track.interp_angle(s) + self.rng.normal(0, heading_std, n)
        self._set(x, y, th)

    def init_pose(self, x, y, th, std_xy=0.3, std_th=0.2, n=None):
        n = n or self.p['n_particles']
        self._set(x + self.rng.normal(0, std_xy, n), y + self.rng.normal(0, std_xy, n),
                  th + self.rng.normal(0, std_th, n))

    def _set(self, x, y, th):
        self.x, self.y, self.th = x.astype(float), y.astype(float), wrap_angle(th)
        self.w = np.full(len(x), 1.0 / len(x))
        self.initialized = True
        self.updates = 0

    # ------------------------------------------------------------- motion
    def slip_lateral_velocity(self, vx, wz):
        """Lateral velocity of the reference point from the steady-state single-track
        model, used when the odometry reports no lateral velocity:
            beta = (l_r - v^2 / (mu g C_r)) * yaw_rate / v,   v_y = v * beta
        """
        return float(np.clip((self.p['lr'] - self.p['c_beta'] * vx * vx) * wz, -3.0, 3.0))

    def predict(self, vx, vy, wz, dt):
        """Propagate with body-frame velocities (odometry twist) over dt seconds."""
        if not self.initialized or dt <= 0:
            return
        if self.p['slip_model'] and abs(vy) < 1e-6:
            vy = self.slip_lateral_velocity(vx, wz)
        n = len(self.x)
        p = self.p
        dxb, dyb, dth = vx * dt, vy * dt, wz * dt
        dist = abs(dxb) + abs(dyb)
        sx = p['a_trans'] * dist + p['b_trans'] * dt * 40.0
        sy = p['a_lat'] * dist + p['b_trans'] * dt * 40.0
        sth = p['a_rot'] * abs(dth) + p['b_rot'] * dt * 40.0 + 0.02 * dist
        nx = dxb + self.rng.normal(0, sx, n)
        ny = dyb + self.rng.normal(0, sy, n)
        nth = dth + self.rng.normal(0, sth, n)
        # integrate at mid heading
        thm = self.th + 0.5 * nth
        c, s = np.cos(thm), np.sin(thm)
        self.x += c * nx - s * ny
        self.y += s * nx + c * ny
        self.th = wrap_angle(self.th + nth)

    # ------------------------------------------------------------- sensor
    def update(self, ranges, angle_min, angle_inc):
        if not self.initialized:
            return
        p = self.p
        ranges = np.asarray(ranges, float)
        nb = len(ranges)
        idx = np.linspace(0, nb - 1, int(p['n_beams'])).astype(int)
        z = ranges[idx]
        ang = angle_min + idx * angle_inc
        ok = np.isfinite(z) & (z > 0.05)
        z = np.minimum(z[ok], p['max_range'])
        ang = ang[ok]
        if len(z) < 10:
            return
        # Beams much shorter than the map predicts at the current estimate hit something
        # that is not in the map (an obstacle). They carry no information about the pose
        # and bias the filter, so they are left out (only once the filter has converged).
        if self.converged():
            ex, ey, eth, _ = self.estimate()
            r_mean = self.map.raycast(np.array([ex + p['laser_offset'] * np.cos(eth)]),
                                      np.array([ey + p['laser_offset'] * np.sin(eth)]),
                                      np.array([eth]), ang, p['max_range'])[0]
            keep = z > r_mean - p['short_reject']
            if keep.sum() >= 20:
                z, ang = z[keep], ang[keep]
        lx = self.x + p['laser_offset'] * np.cos(self.th)
        ly = self.y + p['laser_offset'] * np.sin(self.th)
        r = self.map.raycast(lx, ly, self.th, ang, p['max_range'])   # (N,B)

        zz = z[None, :]
        prob = p['z_hit'] * np.exp(-0.5 * ((zz - r) / p['sigma_hit']) ** 2) / (
            np.sqrt(2 * np.pi) * p['sigma_hit'])
        short = (zz < r) * p['lambda_short'] * np.exp(-p['lambda_short'] * zz)
        prob += p['z_short'] * short
        prob += p['z_max'] * (zz >= p['max_range'] - 0.05)
        prob += p['z_rand'] / p['max_range']
        logw = np.sum(np.log(prob), axis=1) * p['squash']
        # particles inside walls are impossible
        inside = self.map.dist_at(self.x, self.y) > 0.05
        logw = np.where(inside, logw, -1e9)
        logw += np.log(self.w + 1e-300)
        logw -= logw.max()
        w = np.exp(logw)
        self.w = w / w.sum()
        self.updates += 1
        self._resample_if_needed()

    def _resample_if_needed(self):
        n_eff = 1.0 / np.sum(self.w ** 2)
        n = len(self.w)
        target = n
        # shrink from the large initial set once converged
        if n > self.p['n_particles']:
            std = np.sqrt(np.cov(self.x, self.y, aweights=self.w).trace())
            if std < 0.3 or self.updates > 60:
                target = self.p['n_particles']
        if n_eff < 0.5 * n or target != n:
            self._low_variance_resample(target)

    def _low_variance_resample(self, m):
        cs = np.cumsum(self.w)
        cs[-1] = 1.0
        u = (self.rng.random() + np.arange(m)) / m
        i = np.searchsorted(cs, u)
        self.x, self.y, self.th = self.x[i].copy(), self.y[i].copy(), self.th[i].copy()
        self.w = np.full(m, 1.0 / m)

    # ------------------------------------------------------------- output
    def estimate(self):
        w = self.w
        x = np.sum(w * self.x)
        y = np.sum(w * self.y)
        th = np.arctan2(np.sum(w * np.sin(self.th)), np.sum(w * np.cos(self.th)))
        var_xy = np.sum(w * ((self.x - x) ** 2 + (self.y - y) ** 2))
        return x, y, th, np.sqrt(var_xy)

    def converged(self):
        if not self.initialized:
            return False
        return self.estimate()[3] < 0.35 and len(self.x) <= self.p['n_particles']
