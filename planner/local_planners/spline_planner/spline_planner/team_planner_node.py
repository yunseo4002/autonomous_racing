"""
team_stack 의 ADAM III 플래너 (ADAM III 경유점/회피 방향 + QP 경로) 를 원본 race_stack 에서 돌리는 노드.

기존 spline_planner / adam_planner_node 자리를 그대로 대체한다 (토픽 동일, 노드 이름 spliner_node).
  sub: /perception/obstacles, /car_state/pose, /car_state/frenet/odom,
       /global_waypoints, /global_waypoints_scaled
  pub: /planner/avoidance/otwpnts (OTWpntArray), /planner/avoidance/markers

알고리즘 본체: spline_planner/team_planner/ (team_stack/planning 과 같은 코드)
변환(전역 웨이포인트 s <-> 플래너 s, 0.1 m 인덱스 정렬): team_planner/bridge.py

state machine / local_planner 와의 약속 (adam_planner_node 와 동일)
  - 앞쪽 horizon 안에 장애물이 있거나 경로가 레이스라인에서 벗어나 있으면 항상 경로를 낸다.
  - 웨이포인트는 전역 웨이포인트 인덱스와 같은 s_m 에 연속으로 둔다.
  - 좌우 결정 유지(commit)는 플래너 안에서 하므로 last_switch_time 은 0.
  - 위치는 /car_state/pose (파티클 필터 추정값) 만 쓴다. GT 사용 없음.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')   # numpy BLAS 스레드 폭주 방지 (다른 노드 CPU 확보)
import math
import time

import numpy as np
import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from f110_msgs.msg import ObstacleArray, OTWpntArray, Wpnt, WpntArray
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from rclpy.node import Node
from rclpy.qos import QoSProfile
from std_msgs.msg import Float32
from visualization_msgs.msg import Marker, MarkerArray

from spline_planner.team_planner.bridge import PLAN_DEFAULTS, TeamPlannerBridge


class TeamPlannerNode(Node):
    def __init__(self):
        super().__init__('spliner_node')
        self.declare_parameter('rate_hz', 20.0)
        self.declare_parameter('trajectory', 'qp')        # qp / bezier
        self.declare_parameter('measure', False)
        # lidar for the obstacle outlines (a turned cube is a diamond; see bridge.py)
        self.declare_parameter('use_scan', True)
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('scan_offset', 0.27)    # lidar ahead of base_link [m]
        self.declare_parameter('scan_max_range', 6.0)
        self.prm = {}
        for k, v in PLAN_DEFAULTS.items():
            if isinstance(v, (int, float)):
                self.declare_parameter('plan.' + k, float(v))
                self.prm[k] = float(self.get_parameter('plan.' + k).value)
        self.bridge = None
        self.gb = None
        self.v_scaled = None
        self.obstacles = []
        self.pose = None          # (x, y, yaw)
        self.cur_s = None
        self.cur_vs = 0.0
        self.scan = None
        q = QoSProfile(depth=10)
        self.create_subscription(ObstacleArray, '/perception/obstacles', self._obs_cb, q)
        self.create_subscription(Odometry, '/car_state/frenet/odom', self._frenet_cb, q)
        self.create_subscription(PoseStamped, '/car_state/pose', self._pose_cb, q)
        self.create_subscription(WpntArray, '/global_waypoints', self._gb_cb, q)
        self.create_subscription(WpntArray, '/global_waypoints_scaled', self._gb_scaled_cb, q)
        if bool(self.get_parameter('use_scan').value):
            from rclpy.qos import qos_profile_sensor_data
            self.create_subscription(LaserScan, str(self.get_parameter('scan_topic').value),
                                     self._scan_cb, qos_profile_sensor_data)
        self.ot_pub = self.create_publisher(OTWpntArray, '/planner/avoidance/otwpnts', q)
        self.mrk_pub = self.create_publisher(MarkerArray, '/planner/avoidance/markers', q)
        self.measuring = bool(self.get_parameter('measure').value)
        if self.measuring:
            self.lat_pub = self.create_publisher(Float32, '/planner/avoidance/latency', q)
        self.create_timer(1.0 / float(self.get_parameter('rate_hz').value), self._loop)
        self.get_logger().info('team ADAM III planner node started (team_planner)')

    # --------------------------------------------------------------- callbacks
    def _obs_cb(self, msg):
        self.obstacles = list(msg.obstacles)

    def _frenet_cb(self, msg):
        self.cur_s = msg.pose.pose.position.x
        self.cur_vs = msg.twist.twist.linear.x

    def _pose_cb(self, msg):
        q = msg.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        self.pose = (msg.pose.position.x, msg.pose.position.y, yaw)
        self.pose_t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec

    def _scan_cb(self, msg):
        r = np.asarray(msg.ranges, dtype=float)
        a = msg.angle_min + np.arange(len(r)) * msg.angle_increment
        ok = np.isfinite(r) & (r > msg.range_min) & (r < float(self.get_parameter('scan_max_range').value))
        self.scan = (r[ok], a[ok], msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec)

    def _scan_map(self):
        """Lidar points in the map frame, using the latest pose estimate."""
        if self.scan is None or self.pose is None:
            return None, None
        r, a, t_scan = self.scan
        x, y, yaw = self.pose
        # move the pose to the scan time (the pose estimate lags the lidar; at 3 m/s a
        # 50 ms gap would shift every obstacle outline by 15 cm)
        dt = float(np.clip(t_scan - getattr(self, 'pose_t', t_scan), -0.15, 0.15))
        x += self.cur_vs * dt * math.cos(yaw)
        y += self.cur_vs * dt * math.sin(yaw)
        off = float(self.get_parameter('scan_offset').value)
        sx, sy = x + off * math.cos(yaw), y + off * math.sin(yaw)
        ang = yaw + a
        pts = np.stack([sx + r * np.cos(ang), sy + r * np.sin(ang)], 1)
        return pts, (sx, sy)

    def _gb_cb(self, msg):
        if self.bridge is not None or len(msg.wpnts) < 10:
            return
        self.bridge = TeamPlannerBridge(msg.wpnts, self.prm,
                                        str(self.get_parameter('trajectory').value))
        if self.v_scaled is not None:
            self.bridge.set_speed(self.v_scaled)
        self.get_logger().info(f'track loaded: {self.bridge.n_gb} wpnts, '
                               f'{self.bridge.track.length:.2f} m')

    def _gb_scaled_cb(self, msg):
        v = np.array([w.vx_mps for w in msg.wpnts])
        if self.v_scaled is None or len(v) != len(self.v_scaled) or np.any(np.abs(v - self.v_scaled) > 1e-6):
            self.v_scaled = v
            if self.bridge is not None:
                self.bridge.set_speed(v)

    # -------------------------------------------------------------------- main
    def _loop(self):
        if self.bridge is None or self.pose is None or self.cur_s is None:
            return
        t0 = time.perf_counter()
        x, y, yaw = self.pose
        try:
            pts, sensor = self._scan_map()
            path, wps = self.bridge.plan(x, y, yaw, max(self.cur_vs, 0.0), self.obstacles,
                                         scan_xy=pts, sensor_xy=sensor)
        except Exception as e:  # never kill the node in a race
            self.get_logger().error(f'plan failed: {e}', throttle_duration_sec=1.0)
            return
        need = (self.bridge.obstacles_ahead(self.obstacles, self.cur_s,
                                            self.prm['horizon_max'] + 4.0)
                or float(np.max(np.abs(path['d']))) > 0.03)
        msg = OTWpntArray()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.last_switch_time = TimeMsg(sec=0, nanosec=0)
        msg.side_switch = False
        if need and wps:
            mode = self.bridge.planner.mode
            msg.ot_line = 'team_adam_blocked' if path['blocked'] else f'team_adam_{mode}'
            d_max = max(path['d'], key=abs)
            msg.ot_side = 'left' if d_max > 0 else 'right'
            for k, w in enumerate(wps):
                wp = Wpnt()
                wp.id = k
                wp.s_m, wp.d_m = w['s_m'], w['d_m']
                wp.x_m, wp.y_m = w['x_m'], w['y_m']
                wp.d_left, wp.d_right = w['d_left'], w['d_right']
                wp.psi_rad, wp.kappa_radpm = w['psi_rad'], w['kappa_radpm']
                wp.vx_mps, wp.ax_mps2 = w['vx_mps'], 0.0
                msg.wpnts.append(wp)
        self.ot_pub.publish(msg)
        self._markers(wps if (need and wps) else [], path['blocked'])
        if self.measuring:
            self.lat_pub.publish(Float32(data=float(time.perf_counter() - t0)))

    def _markers(self, wps, blocked):
        arr = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        if wps:
            m = Marker()
            m.header.frame_id = 'map'
            m.header.stamp = self.get_clock().now().to_msg()
            m.ns, m.id, m.type, m.action = 'team_adam_path', 0, Marker.LINE_STRIP, Marker.ADD
            m.scale.x = 0.06
            m.color.r, m.color.g, m.color.b, m.color.a = ((1.0, 0.1, 0.1, 1.0) if blocked
                                                          else (0.0, 0.8, 1.0, 1.0))
            m.pose.orientation.w = 1.0
            m.points = [Point(x=w['x_m'], y=w['y_m'], z=0.05) for w in wps]
            arr.markers.append(m)
        self.mrk_pub.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = TeamPlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()

