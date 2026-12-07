"""Shared ROS helpers: parameters for the map files, message conversions."""
import os

import numpy as np
from geometry_msgs.msg import Quaternion


def yaw_to_quat(yaw):
    q = Quaternion()
    q.z = float(np.sin(yaw / 2.0))
    q.w = float(np.cos(yaw / 2.0))
    return q


def quat_to_yaw(q):
    return float(np.arctan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z)))


def declare_map_params(node):
    """map_dir/map_name.yaml + map_dir/global_waypoints.json (race_stack map folder)."""
    node.declare_parameter('map_dir', '')
    node.declare_parameter('map_name', 'berlin')
    node.declare_parameter('raceline_key', 'global_traj_wpnts_iqp')
    map_dir = os.path.expanduser(node.get_parameter('map_dir').value)
    name = node.get_parameter('map_name').value
    yaml_path = os.path.join(map_dir, name + '.yaml')
    wp_path = os.path.join(map_dir, 'global_waypoints.json')
    for f in (yaml_path, wp_path):
        if not os.path.isfile(f):
            raise RuntimeError(f'[team_stack] missing map file: {f} (check the map_dir argument)')
    return yaml_path, wp_path, node.get_parameter('raceline_key').value


def params_with_prefix(node, prefix, defaults):
    """Declare every key of `defaults` as '<prefix>.<key>' and return the resulting dict."""
    out = {}
    for k, v in defaults.items():
        if isinstance(v, (list, tuple)):
            v = [float(x) for x in v]
        name = f'{prefix}.{k}'
        node.declare_parameter(name, v)
        out[k] = node.get_parameter(name).value
        if isinstance(v, list):
            out[k] = tuple(out[k])
    return out
