"""ROS2 node: single local planner (race line + obstacle avoidance).

planner_type adam3 (default): ADAM III waypoints / passing sides for the whole obstacle
group + corridor QP trajectory.  planner_type qp: corridor QP with its own side choice.

Subscribes : /team/pf/odom (Odometry), /team/obstacles (f110_msgs/ObstacleArray)
Publishes  : /team/local_path (f110_msgs/WpntArray: x, y, s, d, psi, kappa, vx)
             /team/local_path/markers (MarkerArray) for RViz
"""
import numpy as np
import rclpy
from f110_msgs.msg import ObstacleArray, Wpnt, WpntArray
from nav_msgs.msg import Odometry
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point

from team_stack.common.track import Track, wrap_angle
from team_stack.nodes.common_io import declare_map_params, params_with_prefix, quat_to_yaw
from team_stack.planning.adam3_planner import Adam3Planner
from team_stack.planning.local_planner import LocalPlanner

PLAN_DEFAULTS = dict(ds=0.2, horizon_time=1.6, horizon_min=6.0, horizon_max=16.0,
                     car_width=0.26, car_length=0.58, wall_margin=0.22, obs_margin=0.28,
                     obs_s_pad=0.5, w_ref=1.0, w_d1=8.0, w_d2=600.0, v_smooth_ref=4.0,
                     kappa_max=1.1, gap_cap=1.0, gap_tie=0.1, side_hysteresis=0.25,
                     decide_pad=0.6, decide_inflate=0.15, commit_dist=2.0, commit_time=0.8, speed_scale=0.8, a_lat_max=8.0, narrow_width=1.0, gap_weight=10.0,
                     gap_inflate=0.1,
                     a_dev_max=5.0, a_dev_plan=7.0,
                     a_brake=7.0, v_min=1.5, reanchor_dist=0.30, w_0=500.0)


class _Obs:
    """Planner view of an f110_msgs/Obstacle."""

    def __init__(self, m, track):
        self.id = m.id
        self.s_start = m.s_start
        self.s_lo = 0.0
        self.s_hi = float(np.mod(m.s_end - m.s_start, track.length))
        self.d_lo, self.d_hi = m.d_right, m.d_left


class PlannerNode(Node):
    def __init__(self):
        super().__init__('team_planner')
        _, wp_path, key = declare_map_params(self)
        self.declare_parameter('pose_topic', '/team/pf/odom')
        self.declare_parameter('rate_hz', 40.0)
        self.declare_parameter('planner_type', 'adam3')   # 'adam3' or 'qp'
        self.declare_parameter('adam3_trajectory', 'qp')  # 'qp' or 'bezier'
        prm = params_with_prefix(self, 'plan', PLAN_DEFAULTS)
        self.track = Track.from_json(wp_path, key)
        if self.get_parameter('planner_type').value == 'adam3':
            prm['trajectory'] = self.get_parameter('adam3_trajectory').value
            self.planner = Adam3Planner(self.track, prm)
        else:
            self.planner = LocalPlanner(self.track, prm)
        self.get_logger().info(f"planner: {self.get_parameter('planner_type').value}")
        self.odom = None
        self.obstacles = []
        self.pub = self.create_publisher(WpntArray, '/team/local_path', 10)
        self.pub_mk = self.create_publisher(MarkerArray, '/team/local_path/markers', 1)
        self.create_subscription(Odometry, self.get_parameter('pose_topic').value,
                                 self.on_odom, 20)
        self.create_subscription(ObstacleArray, '/team/obstacles', self.on_obs, 10)
        self.create_timer(1.0 / self.get_parameter('rate_hz').value, self.step)

    def on_odom(self, msg):
        self.odom = msg

    def on_obs(self, msg):
        self.obstacles = [_Obs(m, self.track) for m in msg.obstacles]

    def step(self):
        if self.odom is None or self.odom.pose.covariance[14] > 0.5:
            return
        p = self.odom.pose.pose
        x, y, th = p.position.x, p.position.y, quat_to_yaw(p.orientation)
        v = abs(self.odom.twist.twist.linear.x)
        s, d = self.track.to_frenet(x, y)
        epsi = wrap_angle(th - float(self.track.interp_angle(s[0])))
        path = self.planner.plan(float(s[0]), float(d[0]), epsi, v, self.obstacles)
        out = WpntArray()
        out.header.stamp = self.odom.header.stamp
        out.header.frame_id = 'map'
        for i in range(len(path['x'])):
            w = Wpnt()
            w.id = i
            w.s_m, w.d_m = float(path['s'][i]), float(path['d'][i])
            w.x_m, w.y_m = float(path['x'][i]), float(path['y'][i])
            w.psi_rad, w.kappa_radpm = float(path['psi'][i]), float(path['kappa'][i])
            w.vx_mps = float(path['v'][i])
            out.wpnts.append(w)
        self.pub.publish(out)
        m = Marker()
        m.header = out.header
        m.ns, m.id, m.type, m.action = 'team_local_path', 0, Marker.LINE_STRIP, Marker.ADD
        m.scale.x = 0.05
        m.color.g, m.color.b, m.color.a = 0.8, 1.0, 1.0
        if path['blocked']:
            m.color.r, m.color.g, m.color.b = 1.0, 0.1, 0.1
        m.pose.orientation.w = 1.0
        m.points = [Point(x=float(a), y=float(b), z=0.05) for a, b in zip(path['x'], path['y'])]
        self.pub_mk.publish(MarkerArray(markers=[m]))


def main():
    rclpy.init()
    node = PlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
