#!/usr/bin/env python3
"""Offline test of the team stack in f1tenth_gym, without ROS.

Runs the same algorithm classes as the ROS nodes (PF -> detector -> planner -> MPC)
in a single loop, with random static box obstacles drawn into the simulator's copy of
the map (the stack itself only ever sees the clean map). Odometry velocities get
Gaussian noise. Lap time / lap count are measured from the simulator pose, exactly
like an external race manager would; the stack never reads that pose.

Example:
  python3 tools/offline_sim.py --map /path/to/berlin.yaml \
      --waypoints /path/to/global_waypoints.json --obstacles 3 --seed 1 --time 60
"""
import argparse
import os
import shutil
import sys
import tempfile
import time

import numpy as np
import yaml
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from team_stack.common.occupancy import OccMap               # noqa: E402
from team_stack.common.track import Track, wrap_angle       # noqa: E402
from team_stack.localization.pf import ParticleFilter       # noqa: E402
from team_stack.perception.detector import ObstacleDetector  # noqa: E402
from team_stack.planning.local_planner import LocalPlanner  # noqa: E402
from team_stack.planning.adam3_planner import Adam3Planner  # noqa: E402
from team_stack.control.mpc import PathMPC                  # noqa: E402

SIM_PARAMS = {  # race_stack stack_master/config/SIM/sim_params.yaml (2025, linear-tyre ST model)
    'mu': 1.0489, 'C_Sf': 4.718, 'C_Sr': 5.4562, 'lf': 0.15875, 'lr': 0.17145,
    'h': 0.074, 'm': 3.47, 'I': 0.04712, 's_min': -0.4189, 's_max': 0.4189,
    'sv_min': -3.2, 'sv_max': 3.2, 'v_switch': 7.319, 'a_max': 9.51,
    'v_min': -5.0, 'v_max': 20.0, 'width': 0.2032, 'length': 0.58}


def place_obstacles(track, n, rng, size=(0.3, 0.45), min_gap_s=5.0):
    obs = []
    tries = 0
    while len(obs) < n and tries < 1000:
        tries += 1
        s = rng.uniform(5.0, track.length - 3.0)
        if any(abs(track.ds_signed(s, o[0])) < min_gap_s for o in obs):
            continue
        dl = track.interp(track.d_left, s)
        dr = track.interp(track.d_right, s)
        a = rng.uniform(*size)
        lo, hi = max(-dr + a, -0.9), min(dl - a, 0.9)
        if lo >= hi:
            continue
        d = rng.uniform(lo, hi)
        obs.append((s, d, a))
    return obs


def draw_map(map_yaml, track, obstacles, out_dir):
    with open(map_yaml) as f:
        meta = yaml.safe_load(f)
    img_path = os.path.join(os.path.dirname(map_yaml), meta['image'])
    img = Image.open(img_path).convert('L')
    dr = ImageDraw.Draw(img)
    res, ox, oy = meta['resolution'], meta['origin'][0], meta['origin'][1]
    H = img.size[1]
    for s, d, a in obstacles:
        x, y = track.to_cart(s, d)
        c = (float(x) - ox) / res
        r = H - (float(y) - oy) / res
        h = a / 2 / res
        dr.rectangle([c - h, r - h, c + h, r + h], fill=0)
    base = os.path.join(out_dir, 'simmap')
    img.save(base + '.png')
    meta['image'] = 'simmap.png'
    with open(base + '.yaml', 'w') as f:
        yaml.safe_dump(meta, f)
    return base


def kv(items):
    out = {}
    for it in items or []:
        k, v = it.split('=')
        try:
            out[k] = float(v)
        except ValueError:
            out[k] = v
    return out


def run(args):
    import gymnasium as _g
    import f110_gym  # noqa: F401  (registers the environment)
    rng = np.random.default_rng(args.seed)
    track = Track.from_json(args.waypoints)
    occ = OccMap(args.map)
    obstacles = place_obstacles(track, args.obstacles, rng)
    tmp = tempfile.mkdtemp()
    sim_map = draw_map(args.map, track, obstacles, tmp)
    env = _g.make('f110_gym:f110-v0', map=sim_map, map_ext='.png', params=SIM_PARAMS,
                  num_agents=1, timestep=0.01,
                  disable_env_checker=True).unwrapped
    x0, y0 = track.to_cart(0.0, 0.0)
    th0 = float(track.interp_angle(0.0))
    obs, _, _, _ = env.reset(np.array([[float(x0), float(y0), th0]]))

    pf = ParticleFilter(occ, dict(n_particles=args.particles, **kv(args.pf)))
    pf.init_on_track(track)
    det = ObstacleDetector(occ, track)
    PL = Adam3Planner if args.planner == 'adam3' else LocalPlanner
    planner = PL(track, dict(speed_scale=args.speed_scale, a_lat_max=args.a_lat,
                                       **kv(args.plan)))
    mpc = PathMPC(kv(args.mpc))
    det.p.update(kv(args.det))
    angle_min, angle_inc = -4.7 / 2, 4.7 / 1080   # what gym_bridge publishes

    steer, v_cmd = 0.0, 0.0
    t = 0.0
    laps, lap_times, lap_start = 0, [], 0.0
    s_prev = 0.0
    progress = 0.0
    pf_err, comp = [], []
    confirmed = []
    trace = []
    tick = 0
    result = 'time'
    while t < args.time:
        obs, _, _, _ = env.step(np.array([[steer, v_cmd]]))
        t += 0.01
        tick += 1
        gx, gy, gth = obs['poses_x'][0], obs['poses_y'][0], obs['poses_theta'][0]
        if obs['collisions'][0]:
            if args.debug:
                sc = np.array(obs['scans'][0]); i = int(np.argmin(sc))
                print(f'COLLISION t={t:.2f} min range {sc[i]:.3f} at beam angle {angle_min + i * angle_inc:.2f} '
                      f'pose=({gx:.2f},{gy:.2f},{gth:.2f}) v={obs["linear_vels_x"][0]:.2f}')
            result = 'collision'
            break
        # lap counting from the simulator pose (race-manager role)
        s_now, _ = track.to_frenet(gx, gy)
        step = float(track.ds_signed(s_now[0], s_prev))
        progress += step
        s_prev = s_now[0]
        if progress >= track.length:
            progress -= track.length
            laps += 1
            lap_times.append(t - lap_start)
            lap_start = t
            if laps >= args.laps:
                result = 'laps'
                break
        if tick % 2:
            continue
        # ---------------- stack (50 Hz) ----------------
        c0 = time.perf_counter()
        vx = obs['linear_vels_x'][0] + rng.normal(0, args.odom_noise)
        vy = 0.0  # the simulator odometry reports no lateral velocity
        wz = obs['ang_vels_z'][0] + rng.normal(0, args.odom_noise)
        pf.predict(vx, vy, wz, 0.02)
        if tick % 4 == 0:
            pf.update(obs['scans'][0], angle_min, angle_inc)
        ex, ey, eth, _ = pf.estimate()
        if args.gt_debug:  # debugging only: isolates control from localisation
            ex, ey, eth = gx, gy, gth
        if not pf.converged():
            steer, v_cmd = 0.0, 0.0
            comp.append(time.perf_counter() - c0)
            if args.debug and tick % 50 == 0:
                print(f't={t:5.2f} not converged est=({ex:6.2f},{ey:6.2f}) gt=({gx:6.2f},{gy:6.2f}) np={len(pf.x)}')
            continue
        pf_err.append(np.hypot(ex - gx, ey - gy))
        if tick % 4 == 0:
            confirmed = det.update(obs['scans'][0], angle_min, angle_inc, ex, ey, eth)
        s_c, d_c = track.to_frenet(ex, ey)
        epsi = wrap_angle(eth - track.interp_angle(s_c[0]))
        path = planner.plan(s_c[0], d_c[0], epsi, abs(vx), confirmed)
        steer, v_cmd, dbg = mpc.compute(ex, ey, eth, vx, path, yaw_rate=wz)
        comp.append(time.perf_counter() - c0)
        if args.trace:
            sg, dg = track.to_frenet(gx, gy)
            trace.append((t, sg[0], dg[0], obs['linear_vels_x'][0], v_cmd, steer,
                          float(track.interp(track.vx, sg[0])), dbg['e_y'], path['d'][0],
                          float(np.hypot(ex - gx, ey - gy))))
        if args.debug and (tick % 50 == 0 or (args.dbg_from <= t <= args.dbg_to and tick % 4 == 0)):
            print(f'ey={dbg["e_y"]:5.2f} epsi={dbg["e_psi"]:5.2f} d={d_c[0]:5.2f} k0={path["kappa"][3]:5.2f} vy={vy:5.2f} wz={wz:5.2f} col={obs["collisions"][0]}')
            for o in confirmed:
                print(f'   obs id={o.id} s=[{o.s_start:.2f},{o.s_end:.2f}] d=[{o.d_lo:.2f},{o.d_hi:.2f}] hits={o.hits} mode={getattr(planner, "mode", "")}')
            print(f'   path d[0:40:5]={np.round(path["d"][0:40:5],2)} lb={np.round(path["lb"][0:40:5],2)} ub={np.round(path["ub"][0:40:5],2)}')
            print(f't={t:5.2f} gt=({gx:6.2f},{gy:6.2f},{gth:5.2f}) est=({ex:6.2f},{ey:6.2f},{eth:5.2f}) '
                  f'v={vx:5.2f} cmd=({steer:5.2f},{v_cmd:5.2f}) np={len(pf.x)} obs={len(confirmed)} '
                  f'prog={progress:6.2f}')

    shutil.rmtree(tmp, ignore_errors=True)
    if args.trace:
        np.save(args.trace, np.array(trace))
    flying = lap_times[1:] if len(lap_times) > 1 else lap_times
    return dict(result=result, laps=laps, lap_times=lap_times,
                best=min(flying) if flying else None,
                pf_err_mean=float(np.mean(pf_err)) if pf_err else None,
                pf_err_max=float(np.max(pf_err)) if pf_err else None,
                comp_ms=1000 * float(np.mean(comp)) if comp else None,
                comp_ms_max=1000 * float(np.max(comp)) if comp else None,
                sim_time=t, obstacles=[(round(s, 2), round(d, 2), round(a, 2))
                                       for s, d, a in obstacles])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', required=True)
    ap.add_argument('--waypoints', required=True)
    ap.add_argument('--obstacles', type=int, default=1)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--time', type=float, default=180.0)
    ap.add_argument('--laps', type=int, default=10)
    ap.add_argument('--speed_scale', type=float, default=1.0)
    ap.add_argument('--a_lat', type=float, default=8.0)
    ap.add_argument('--particles', type=int, default=1200)
    ap.add_argument('--odom_noise', type=float, default=0.05)
    ap.add_argument('--plan', nargs='*', help='planner params key=value')
    ap.add_argument('--mpc', nargs='*', help='MPC params key=value')
    ap.add_argument('--det', nargs='*', help='detector params key=value')
    ap.add_argument('--pf', nargs='*', help='particle filter params key=value')
    ap.add_argument('--trace', default='')
    ap.add_argument('--gt_debug', action='store_true')
    ap.add_argument('--planner', default='qp', choices=['qp', 'adam3'])
    ap.add_argument('--debug', action='store_true')
    ap.add_argument('--dbg_from', type=float, default=1e9)
    ap.add_argument('--dbg_to', type=float, default=-1)
    a = ap.parse_args()
    r = run(a)
    for k, v in r.items():
        print(f'{k}: {v}')
