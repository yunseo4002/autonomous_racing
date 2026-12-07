"""Linear time-varying MPC for path tracking (lateral) + speed profile tracking.

State relative to the planned path:  z = [e_y, e_psi, delta]
    e_y'   = v * (e_psi + beta),   beta = K_b(v) * kappa,  K_b = l_r - v^2 / (mu g C_r)
    e_psi' = v / (L_eff cos^2 delta_r) * (delta - delta_r),
    delta_r = atan(L_eff * kappa_ref),  L_eff = L + K_us v^2   (understeer gradient K_us)
    delta' = (u - delta) / tau          (steering actuator lag)
The model is linearised along the reference curvature over the horizon, condensed to a
QP in the steering sequence u and solved with a box constraint |u| <= u_max(v), where
u_max(v) = min(max steering, atan(L_eff a_lat_ctrl / v^2)) keeps full lock for low speed.
Steering-rate smoothness is a cost term. The command is computed for the state predicted
one control latency ahead (delay compensation).

References:
  J. Kong, M. Pfeiffer, G. Schildbach, F. Borrelli, "Kinematic and dynamic vehicle models
  for autonomous driving control design", IEEE IV 2015.
  F. Borrelli, A. Bemporad, M. Morari, "Predictive Control for Linear and Hybrid
  Systems", Cambridge University Press 2017 (condensed LTV-MPC).
  R. Rajamani, "Vehicle Dynamics and Control", Springer 2012 (path error dynamics,
  steady-state side slip and understeer gradient of the linear single-track model).
The side slip is not measured (the simulator odometry has no lateral velocity), so it is
estimated from the yaw rate with the steady-state single-track relation above. Without it
the car's heading points at the path while it actually drifts outwards in fast corners.
"""
import numpy as np

from team_stack.common.qp import solve_box_qp
from team_stack.common.track import wrap_angle


class PathMPC:
    def __init__(self, params=None):
        p = dict(
            N=20, dt=0.04,
            wheelbase=0.3302,
            max_steer=0.4189,
            tau=0.06,
            q_ey=12.0, q_epsi=3.0, q_term=4.0,
            r_u=0.2, r_du=25.0,
            latency=0.03,
            speed_preview=0.12,     # [s] look ahead on the speed profile
            ey_slowdown=0.3,        # speed factor loss per metre of lateral error
            v_max=15.0,
            accel_boost=3.0,
            a_fric=14.0,             # [m/s^2] lateral acc. at which no longitudinal force is left
            long_min_share=0.15,     # but keep at least this share (squared)
            decel_max=7.0,           # [m/s^2] braking limit on a straight
            brake_gain=19.0,         # speed loop gain when braking (10 a_max / |v_min| in the sim)
            k_int=0.5, int_leak=0.995, int_max=0.3,
            a_lat_ctrl=30.0,         # [m/s^2] kinematic lateral acc. that sets the steering limit
            model='kinematic',       # 'kinematic' or 'dynamic' (linear single-track)
            q_dey=0.5,               # dynamic model: weight on the lateral error rate
            m=3.47, Iz=0.04712, lf=0.15875, mu=1.0489, C_Sf=4.718, C_Sr=5.4562,
            understeer_grad=0.0028,
            lr=0.17145,              # CoG to rear axle [m]
            c_beta=0.01782,          # 1/(mu g C_Sr) of the sim car  # [rad/(m/s^2)] K_us = (1/C_Sf - 1/C_Sr)/(mu g) of the sim car
        )
        if params:
            p.update(params)
        self.p = p
        self.last_u = 0.0
        self.delta = 0.0            # estimated actual steering angle
        self.ey_int = 0.0

    @staticmethod
    def _project(px, py, x, y):
        d2 = (px - x) ** 2 + (py - y) ** 2
        i = int(np.argmin(d2))
        best = None
        for j in (i - 1, i):
            if j < 0 or j + 1 >= len(px):
                continue
            bx, by = px[j + 1] - px[j], py[j + 1] - py[j]
            L2 = bx * bx + by * by
            t = np.clip(((x - px[j]) * bx + (y - py[j]) * by) / max(L2, 1e-9), 0, 1)
            qx, qy = px[j] + t * bx, py[j] + t * by
            e = np.hypot(x - qx, y - qy)
            if best is None or e < best[0]:
                cross = bx * (y - py[j]) - by * (x - px[j])
                best = (e, j, t, np.sign(cross) * e)
        if best is None:
            return i, 0.0, 0.0
        return best[1], best[2], best[3]

    def compute(self, x, y, th, v, path, dt_since=0.02, yaw_rate=None):
        p = self.p
        L = p['wheelbase']
        # steering estimate: first-order lag towards the last command
        self.delta += (self.last_u - self.delta) * min(dt_since / p['tau'], 1.0)
        # delay compensation: roll the kinematic model forward with the last command
        lat = p['latency']
        x += v * np.cos(th) * lat
        y += v * np.sin(th) * lat
        th += v / L * np.tan(self.delta) * lat
        delta_pred = self.delta + (self.last_u - self.delta) * min(lat / p['tau'], 1.0)

        px, py = path['x'], path['y']
        seg = np.hypot(np.diff(px), np.diff(py))
        arc = np.r_[0.0, np.cumsum(seg)]
        j, t, e_y = self._project(px, py, x, y)
        s0 = arc[j] + t * (arc[j + 1] - arc[j] if j + 1 < len(arc) else 0.0)
        psi_ref = np.interp(s0, arc, np.unwrap(path['psi']))
        e_psi = wrap_angle(th - psi_ref)
        vs = max(v, 0.5)
        if yaw_rate is None:
            yaw_rate = vs * np.tan(self.delta) / L
        beta0 = (p['lr'] - p['c_beta'] * vs ** 2) * yaw_rate / vs
        beta0 = float(np.clip(beta0, -0.3, 0.3))

        # speed command
        v_prof = path['v']
        v_cmd = float(np.interp(s0 + max(v, 1.0) * p['speed_preview'], arc, v_prof))
        v_cmd *= max(0.4, 1.0 - p['ey_slowdown'] * abs(e_y))
        # The drive interface takes a speed set-point and the low-level speed loop is a
        # slow P controller when accelerating; lead compensation makes the car follow the
        # profile instead of lagging behind it.
        # Friction circle: hard braking or accelerating while the tyres already carry a
        # large lateral force makes the car oversteer, so the longitudinal command is
        # scaled down with the measured lateral acceleration |v * yaw_rate|.
        a_lat = abs(v * (yaw_rate if yaw_rate is not None else 0.0))
        f = float(np.sqrt(max(p['long_min_share'], 1.0 - (a_lat / p['a_fric']) ** 2)))
        if v_cmd > v:
            v_cmd = v + (v_cmd - v) * p['accel_boost'] * f
        else:
            # the speed loop brakes with ~brake_gain * (v_cmd - v); keep it below decel_max
            v_cmd = max(v_cmd, v - f * p['decel_max'] / p['brake_gain'])
        v_cmd = min(v_cmd, p['v_max'])

        # reference along the horizon
        N, dt = p['N'], p['dt']
        vk = np.empty(N)
        sk = np.empty(N)
        s_run, v_run = s0, max(v, 0.5)
        for k in range(N):
            sk[k] = s_run
            v_tgt = float(np.interp(s_run, arc, v_prof))
            v_run = v_run + np.clip(v_tgt - v_run, -7.0 * dt, 7.0 * dt)
            vk[k] = max(v_run, 0.5)
            s_run += vk[k] * dt
        kap = np.interp(sk, arc, path['kappa'])
        # steady-state cornering with understeer:  delta = (L + K_us v^2) * kappa
        Leff = L + p['understeer_grad'] * vk ** 2
        dr = np.clip(np.arctan(Leff * kap), -p['max_steer'], p['max_steer'])

        if p['model'] == 'dynamic':
            return self._solve_dynamic(e_y, e_psi, delta_pred, vk, kap, yaw_rate, beta0,
                                       v_cmd, dt_since, L)

        # condensed prediction  Z = Sx z0 + Su U + Sc   (kinematic model)
        nx = 3
        z0 = np.array([e_y, e_psi, delta_pred])
        Kb = p['lr'] - p['c_beta'] * vk ** 2
        a = dt / p['tau']
        Sx = np.zeros((N * nx, nx))
        Su = np.zeros((N * nx, N))
        Sc = np.zeros(N * nx)
        Phi = np.eye(nx)
        Gu = np.zeros((nx, N))
        gc = np.zeros(nx)
        for k in range(N):
            gain = vk[k] * dt / (Leff[k] * np.cos(dr[k]) ** 2)
            # Side slip enters as a known drift along the reference curvature. It is not
            # made a function of the steering decision: in the quasi-static relation the
            # optimiser would "steer out" of the slip, which the real car cannot do.
            beta_k = beta0 if k == 0 else Kb[k] * kap[k]
            A = np.array([[1.0, vk[k] * dt, 0.0],
                          [0.0, 1.0, gain],
                          [0.0, 0.0, 1.0 - a]])
            B = np.array([0.0, 0.0, a])
            c = np.array([vk[k] * dt * beta_k, -gain * dr[k], 0.0])
            Phi = A @ Phi
            Gu = A @ Gu
            Gu[:, k] += B
            gc = A @ gc + c
            Sx[k * nx:(k + 1) * nx] = Phi
            Su[k * nx:(k + 1) * nx] = Gu
            Sc[k * nx:(k + 1) * nx] = gc

        q = np.tile([p['q_ey'], p['q_epsi'], 0.0], N)
        q[-3:] *= p['q_term']
        Q = np.diag(q)
        free = Sx @ z0 + Sc
        H = Su.T @ Q @ Su + p['r_u'] * np.eye(N)
        g = Su.T @ Q @ free - p['r_u'] * dr
        D = np.eye(N) - np.eye(N, k=-1)
        H += p['r_du'] * D.T @ D
        e0 = np.zeros(N); e0[0] = self.last_u
        g -= p['r_du'] * D.T @ e0
        # speed-dependent steering limit: full lock at speed only spins the car
        u_max = np.minimum(p['max_steer'],
                           np.arctan(Leff * p['a_lat_ctrl'] / np.maximum(vk, 0.5) ** 2))
        U = solve_box_qp(2 * H, 2 * g, -u_max, u_max)
        # leaky integral action on the lateral error removes the remaining steady offset
        # caused by model mismatch (tyre model, steering actuator)
        self.ey_int = float(np.clip(self.ey_int * p['int_leak'] + e_y * dt_since,
                                    -p['int_max'], p['int_max']))
        u = float(np.clip(U[0] - p['k_int'] * self.ey_int, -u_max[0], u_max[0]))
        self.last_u = u
        Z = free + Su @ U
        return u, v_cmd, dict(e_y=e_y, e_psi=e_psi, beta=beta0, pred_ey=Z[0::3], U=U)

    # ------------------------------------------------------------------ dynamic model
    def _axle_stiffness(self):
        p = self.p
        L = p['lf'] + p['lr']
        cf = p['mu'] * p['m'] * 9.81 * p['C_Sf'] * p['lr'] / L
        cr = p['mu'] * p['m'] * 9.81 * p['C_Sr'] * p['lf'] / L
        return cf, cr

    def _solve_dynamic(self, e_y, e_psi, delta0, vk, kap, yaw_rate, beta0, v_cmd,
                       dt_since, L):
        """Lateral error dynamics of the linear single-track model (Rajamani 2012, ch. 2):
        z = [e_y, de_y, e_psi, de_psi, delta], disturbance = desired yaw rate v*kappa."""
        from scipy.linalg import expm
        p = self.p
        N, dt = p['N'], p['dt']
        m, Iz, lf, lr = p['m'], p['Iz'], p['lf'], p['lr']
        cf, cr = self._axle_stiffness()
        nx = 5
        v0 = max(vk[0], 0.5)
        # initial lateral-error rates from the measured yaw rate and the slip estimate
        z0 = np.array([e_y, v0 * (e_psi + beta0), e_psi, yaw_rate - v0 * kap[0], delta0])
        Sx = np.zeros((N * nx, nx))
        Su = np.zeros((N * nx, N))
        Sc = np.zeros(N * nx)
        Phi = np.eye(nx)
        Gu = np.zeros((nx, N))
        gc = np.zeros(nx)
        Kus = m / L * (lr / cf - lf / cr)          # understeer gradient [rad/(m/s^2)]
        dr = np.clip(np.arctan(L * kap) + Kus * vk ** 2 * kap, -p['max_steer'], p['max_steer'])
        for k in range(N):
            v = max(vk[k], 1.0)
            Ac = np.zeros((nx, nx))
            Ac[0, 1] = 1.0
            Ac[1, 1] = -(cf + cr) / (m * v)
            Ac[1, 2] = (cf + cr) / m
            Ac[1, 3] = (-cf * lf + cr * lr) / (m * v)
            Ac[1, 4] = cf / m
            Ac[2, 3] = 1.0
            Ac[3, 1] = -(cf * lf - cr * lr) / (Iz * v)
            Ac[3, 2] = (cf * lf - cr * lr) / Iz
            Ac[3, 3] = -(cf * lf ** 2 + cr * lr ** 2) / (Iz * v)
            Ac[3, 4] = cf * lf / Iz
            Ac[4, 4] = -1.0 / p['tau']
            Bc = np.zeros(nx); Bc[4] = 1.0 / p['tau']
            Ec = np.zeros(nx)
            Ec[1] = -(cf * lf - cr * lr) / (m * v) - v
            Ec[3] = -(cf * lf ** 2 + cr * lr ** 2) / (Iz * v)
            M = np.zeros((nx + 2, nx + 2))
            M[:nx, :nx] = Ac
            M[:nx, nx] = Bc
            M[:nx, nx + 1] = Ec * (v * kap[k])
            Md = expm(M * dt)
            A, B, c = Md[:nx, :nx], Md[:nx, nx], Md[:nx, nx + 1]
            Phi = A @ Phi
            Gu = A @ Gu
            Gu[:, k] += B
            gc = A @ gc + c
            Sx[k * nx:(k + 1) * nx] = Phi
            Su[k * nx:(k + 1) * nx] = Gu
            Sc[k * nx:(k + 1) * nx] = gc
        q = np.tile([p['q_ey'], p['q_dey'], p['q_epsi'], 0.0, 0.0], N)
        q[-nx:] *= p['q_term']
        Q = np.diag(q)
        free = Sx @ z0 + Sc
        H = Su.T @ Q @ Su + p['r_u'] * np.eye(N)
        g = Su.T @ Q @ free - p['r_u'] * dr
        D = np.eye(N) - np.eye(N, k=-1)
        H += p['r_du'] * D.T @ D
        e0 = np.zeros(N); e0[0] = self.last_u
        g -= p['r_du'] * D.T @ e0
        u_max = np.minimum(p['max_steer'],
                           np.arctan((L + Kus * vk ** 2) * p['a_lat_ctrl'] / np.maximum(vk, 0.5) ** 2))
        U = solve_box_qp(2 * H, 2 * g, -u_max, u_max)
        self.ey_int = float(np.clip(self.ey_int * p['int_leak'] + e_y * dt_since,
                                    -p['int_max'], p['int_max']))
        u = float(np.clip(U[0] - p['k_int'] * self.ey_int, -u_max[0], u_max[0]))
        self.last_u = u
        Z = free + Su @ U
        return u, v_cmd, dict(e_y=e_y, e_psi=z0[2], beta=beta0, pred_ey=Z[0::nx], U=U)
