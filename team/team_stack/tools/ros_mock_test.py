#!/usr/bin/env python3
"""Runs the four ROS nodes against f1tenth_gym with a tiny in-process mock of rclpy.

Not a replacement for testing in the real ROS 2 container: it only checks that the node
code (parameters, callbacks, message fields, topic wiring) works end to end, on a machine
without ROS. Message types are generic auto-attribute objects.
"""
import argparse
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))


# ------------------------------------------------------------------ mock messages
class Msg:
    _lists = ()

    def __init__(self, **kw):
        for k in self._lists:
            object.__setattr__(self, k, [])
        for k, v in kw.items():
            object.__setattr__(self, k, v)

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        child = Msg()
        object.__setattr__(self, name, child)
        return child


def mk(name, lists=(), consts=None, defaults=None):
    def init(self, **kw):
        Msg.__init__(self, **kw)
        for k, v in (defaults or {}).items():
            if k not in kw:
                object.__setattr__(self, k, v() if callable(v) else v)
    cls = type(name, (Msg,), {'_lists': lists, '__init__': init})
    for k, v in (consts or {}).items():
        setattr(cls, k, v)
    return cls


def install_mocks(bus):
    def module(name, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m
        return m

    class Param:
        def __init__(self, v):
            self.value = v

    class Node:
        def __init__(self, name, **kw):
            self._params = {}
            self._name = name
            self._timers = []
            bus['nodes'].append(self)

        def declare_parameter(self, name, value=None):
            ov = bus['overrides'].get(self._name, {})
            self._params[name] = ov.get(name, value)

        def get_parameter(self, name):
            return Param(self._params[name])

        def create_publisher(self, typ, topic, qos):
            def publish(msg, topic=topic):
                for cb in bus['subs'].get(topic, []):
                    cb(msg)
                bus['last'][topic] = msg
            return types.SimpleNamespace(publish=publish)

        def create_subscription(self, typ, topic, cb, qos):
            bus['subs'].setdefault(topic, []).append(cb)

        def create_timer(self, period, cb):
            bus['timers'].append([period, 0.0, cb])

        def get_logger(self):
            return types.SimpleNamespace(info=lambda s: print(f'[{self._name}] {s}'),
                                         warn=print, error=print)

        def get_clock(self):
            def now():
                t = bus['time']
                return types.SimpleNamespace(nanoseconds=int(t * 1e9),
                                             to_msg=lambda: Msg(sec=int(t), nanosec=int((t % 1) * 1e9)))
            return types.SimpleNamespace(now=now)

        def destroy_node(self):
            pass

    module('rclpy', init=lambda: None, spin=lambda n: None, try_shutdown=lambda: None)
    module('rclpy.node', Node=Node)
    module('rclpy.qos', qos_profile_sensor_data=10)
    module('geometry_msgs')
    module('geometry_msgs.msg', Quaternion=mk('Quaternion', defaults=dict(x=0.0, y=0.0, z=0.0, w=1.0)),
           Pose=mk('Pose'), PoseArray=mk('PoseArray', lists=('poses',)),
           PoseWithCovarianceStamped=mk('PoseWithCovarianceStamped'),
           Point=mk('Point'))
    module('nav_msgs')
    module('nav_msgs.msg', Odometry=mk('Odometry'))
    module('sensor_msgs')
    module('sensor_msgs.msg', LaserScan=mk('LaserScan'))
    module('visualization_msgs')
    module('visualization_msgs.msg',
           Marker=mk('Marker', lists=('points',),
                     consts=dict(DELETEALL=3, ADD=0, CUBE=1, LINE_STRIP=4)),
           MarkerArray=mk('MarkerArray', lists=('markers',)))
    module('ackermann_msgs')
    module('ackermann_msgs.msg', AckermannDriveStamped=mk('AckermannDriveStamped'))
    module('f110_msgs')
    module('f110_msgs.msg', Obstacle=mk('Obstacle'), ObstacleArray=mk('ObstacleArray', lists=('obstacles',)),
           Wpnt=mk('Wpnt'), WpntArray=mk('WpntArray', lists=('wpnts',)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map_dir', required=True)
    ap.add_argument('--map_name', default='berlin')
    ap.add_argument('--obstacles', type=int, default=3)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--time', type=float, default=40.0)
    args = ap.parse_args()

    bus = dict(nodes=[], subs={}, timers=[], last={}, time=0.0, overrides={})
    install_mocks(bus)
    common = dict(map_dir=args.map_dir, map_name=args.map_name)
    for n in ('team_pf', 'team_perception', 'team_planner'):
        bus['overrides'][n] = dict(common)

    import gymnasium
    import f110_gym  # noqa: F401
    from offline_sim import SIM_PARAMS, draw_map, place_obstacles
    from team_stack.common.track import Track
    from team_stack.nodes import control_node, perception_node, pf_node, planner_node
    import tempfile

    yaml_path = os.path.join(args.map_dir, args.map_name + '.yaml')
    track = Track.from_json(os.path.join(args.map_dir, 'global_waypoints.json'))
    rng = np.random.default_rng(args.seed)
    obstacles = place_obstacles(track, args.obstacles, rng)
    sim_map = draw_map(yaml_path, track, obstacles, tempfile.mkdtemp())
    env = gymnasium.make('f110_gym:f110-v0', map=sim_map, map_ext='.png', params=SIM_PARAMS,
                         num_agents=1, timestep=0.01, disable_env_checker=True).unwrapped
    x0, y0 = track.to_cart(0.0, 0.0)
    obs, _, _, _ = env.reset(np.array([[float(x0), float(y0), float(track.interp_angle(0.0))]]))

    pf_node.PFNode()
    perception_node.PerceptionNode()
    planner_node.PlannerNode()
    control_node.ControlNode()
    Msg_ = sys.modules['nav_msgs.msg'].Odometry
    Scan = sys.modules['sensor_msgs.msg'].LaserScan

    drive = [0.0, 0.0]

    def on_drive(m):
        num = lambda v: v if isinstance(v, float) else 0.0   # unset field = 0 in ROS
        drive[0], drive[1] = num(m.drive.steering_angle), num(m.drive.speed)
    bus['subs'].setdefault('/drive', []).append(on_drive)

    laps, progress, s_prev, lap_t, t_last_lap = 0, 0.0, 0.0, [], 0.0
    step = 0
    while bus['time'] < args.time:
        obs, _, _, _ = env.step(np.array([[drive[0], drive[1]]]))
        bus['time'] += 0.01
        step += 1
        t = bus['time']
        if obs['collisions'][0]:
            print(f'COLLISION at t={t:.2f}')
            break
        stamp = Msg(sec=int(t), nanosec=int((t % 1) * 1e9))
        od = Msg_()
        od.header.stamp = stamp
        od.twist.twist.linear.x = float(obs['linear_vels_x'][0]) + rng.normal(0, 0.05)
        od.twist.twist.linear.y = 0.0
        od.twist.twist.angular.z = float(obs['ang_vels_z'][0]) + rng.normal(0, 0.05)
        for cb in bus['subs'].get('/state_estimation/odom', []):
            cb(od)
        if step % 3 == 0:   # ~33 Hz lidar
            sc = Scan()
            sc.header.stamp = stamp
            sc.ranges = list(obs['scans'][0])
            sc.angle_min, sc.angle_increment = -2.35, 4.7 / 1080   # as gym_bridge publishes
            for cb in bus['subs'].get('/scan', []):
                cb(sc)
        for tm in bus['timers']:
            tm[1] += 0.01
            if tm[1] >= tm[0] - 1e-9:
                tm[1] = 0.0
                tm[2]()
        s_now, _ = track.to_frenet(obs['poses_x'][0], obs['poses_y'][0])
        progress += float(track.ds_signed(s_now[0], s_prev))
        s_prev = s_now[0]
        if progress >= track.length:
            progress -= track.length
            laps += 1
            lap_t.append(round(t - t_last_lap, 2))
            t_last_lap = t
    print('obstacles', [(round(a, 2), round(b, 2)) for a, b, _ in obstacles])
    print('laps', laps, 'lap times', lap_t)


if __name__ == '__main__':
    main()
