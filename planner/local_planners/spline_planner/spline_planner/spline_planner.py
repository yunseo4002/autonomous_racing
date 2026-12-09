"""
ADAM III 기반 정적 장애물 회피 플래너 ROS2 노드 (기존 spline_planner 자리 대체)

알고리즘 본체는 adam_core.py (ROS 의존성 없음). 이 노드는
  - 전역 웨이포인트 / 차량 상태 / 장애물을 받아 adam_core 에 넘기고
  - 결과 경로를 state machine 이 쓰는 /planner/avoidance/otwpnts (OTWpntArray) 로 낸다.

토픽은 기존 spline_planner 와 같아서 state machine, controller 는 그대로 동작한다.
  sub: /perception/obstacles, /car_state/frenet/odom, /car_state/pose,
       /global_waypoints, /global_waypoints_scaled
  pub: /planner/avoidance/otwpnts, /planner/avoidance/markers,
       /planner/avoidance/latency (measure:=true 일 때)

state machine 과의 약속
  - 앞쪽 horizon 안에 장애물이 있으면 (레이스라인이 비어 있어도) 항상 경로를 낸다.
    state machine 은 장애물이 6.9 m 안, |d| < 0.8 이면 TRAILING 으로 가서 감속하므로,
    경로가 있어야 바로 OVERTAKE 로 넘어가 속도를 유지한다.
  - 웨이포인트는 전역 웨이포인트 인덱스와 같은 s 에 0.1 m 간격으로 둔다 (state machine 이 인덱스로 병합).
  - psi_rad, kappa_radpm 을 채운다 (MPC 가 직접 사용).
  - 좌우 전환 히스테리시스는 플래너 안에서 처리하므로 last_switch_time 은 0 으로 둔다.
"""
import math
import time
from typing import List

import numpy as np
import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from f110_msgs.msg import ObstacleArray, OTWpntArray, Wpnt, WpntArray
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import ParameterDescriptor, SetParametersResult
from rclpy.node import Node
from rclpy.qos import QoSProfile
from std_msgs.msg import Float32
from visualization_msgs.msg import Marker, MarkerArray

from spline_planner.adam_core import AdamParams, AdamPlanner, Obstacle, TrackRef

# ROS 파라미터로 노출할 AdamParams 항목 (이름 그대로)
EXPOSED = [
    'horizon', 'gamma', 'car_half_w', 'car_front', 'car_rear',
    'c_pref', 'c_min', 'c_wall', 'obs_min_half', 'obs_max_half', 'obs_inflate',
    'eta', 'zeta', 'kappa_max', 'a_lat', 'a_dec', 'v_min', 'squeeze_clear', 'v_squeeze',
    'w_dev', 'w_clear', 'w_prev', 'w_kappa', 'reuse_tol', 'commit_dist',
]


class AdamPlannerNode(Node):
    def __init__(self):
        super().__init__('spliner_node')
        self.declare_parameter('measure', False)
        self.declare_parameter('debug_candidates', True)
        self.declare_parameter('rate_hz', 20.0)
        self.params = AdamParams()
        for k in EXPOSED:
            self.declare_parameter(k, float(getattr(self.params, k)),
                                   ParameterDescriptor(description=f'AdamParams.{k}'))
            setattr(self.params, k, float(self.get_parameter(k).value))
        self.add_on_set_parameters_callback(self._param_cb)
        self.measuring = bool(self.get_parameter('measure').value)

        self.gb = None
        self.gb_scaled_v = None
        self.track = None
        self.planner = None
        self.obstacles: List = []
        self.cur_s = self.cur_d = None
        self.cur_vs = 0.0
        self.yaw = None

        q = QoSProfile(depth=10)
        self.create_subscription(ObstacleArray, '/perception/obstacles', self._obs_cb, q)
        self.create_subscription(Odometry, '/car_state/frenet/odom', self._frenet_cb, q)
        self.create_subscription(PoseStamped, '/car_state/pose', self._pose_cb, q)
        self.create_subscription(WpntArray, '/global_waypoints', self._gb_cb, q)
        self.create_subscription(WpntArray, '/global_waypoints_scaled', self._gb_scaled_cb, q)

        self.ot_pub = self.create_publisher(OTWpntArray, '/planner/avoidance/otwpnts', q)
        self.mrk_pub = self.create_publisher(MarkerArray, '/planner/avoidance/markers', q)
        if self.measuring:
            self.lat_pub = self.create_publisher(Float32, '/planner/avoidance/latency', q)

        self.n_mrk_last = 0
        self.create_timer(1.0 / float(self.get_parameter('rate_hz').value), self._loop)
        self.get_logger().info('ADAM III planner node started (adam_core)')

    # ------------------------------------------------------------------ params
    def _param_cb(self, params):
        for prm in params:
            if prm.name in EXPOSED:
                setattr(self.params, prm.name, float(prm.value))
                self.get_logger().info(f'{prm.name} = {prm.value}')
        return SetParametersResult(successful=True)

    # --------------------------------------------------------------- callbacks
    def _obs_cb(self, msg: ObstacleArray):
        self.obstacles = list(msg.obstacles)

    def _frenet_cb(self, msg: Odometry):
        self.cur_s = msg.pose.pose.position.x
        self.cur_d = msg.pose.pose.position.y
        self.cur_vs = msg.twist.twist.linear.x

    def _pose_cb(self, msg: PoseStamped):
        q = msg.pose.orientation
        self.yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

    def _gb_cb(self, msg: WpntArray):
        if self.gb is not None or len(msg.wpnts) < 10:
            return
        self.gb = msg.wpnts
        self._build_track()

    def _gb_scaled_cb(self, msg: WpntArray):
        v = np.array([w.vx_mps for w in msg.wpnts])
        if self.gb_scaled_v is None or len(v) != len(self.gb_scaled_v) or np.any(np.abs(v - self.gb_scaled_v) > 1e-6):
            self.gb_scaled_v = v
            self._build_track()

    def _build_track(self):
        if self.gb is None:
            return
        w = self.gb[:-1]          # 마지막 점 = 첫 점 (state machine 과 동일하게 제외)
        v = (self.gb_scaled_v[:-1] if self.gb_scaled_v is not None and len(self.gb_scaled_v) == len(self.gb)
             else np.array([q.vx_mps for q in w]))
        self.track = TrackRef(
            s=np.array([q.s_m for q in w]), x=np.array([q.x_m for q in w]), y=np.array([q.y_m for q in w]),
            psi=np.array([q.psi_rad for q in w]), kappa=np.array([q.kappa_radpm for q in w]), v=v,
            d_left=np.array([q.d_left for q in w]), d_right=np.array([q.d_right for q in w]),
            length=float(self.gb[-1].s_m))
        if self.planner is None:
            self.planner = AdamPlanner(self.track, self.params)
        else:
            self.planner.tr = self.track
        self.get_logger().info(f'track loaded: {self.track.n} pts, {self.track.length:.2f} m')

    # -------------------------------------------------------------------- main
    def _loop(self):
        if self.planner is None or self.cur_s is None:
            return
        t0 = time.perf_counter()
        tr = self.track
        obs = [Obstacle(o.s_center % tr.length, o.d_center, max(o.size, abs(o.d_left - o.d_right)))
               for o in self.obstacles]
        i = int(tr.index(self.cur_s))
        if self.yaw is not None:
            rel_heading = (self.yaw - tr.psi[i] + math.pi) % (2 * math.pi) - math.pi
        else:
            rel_heading = 0.0
        res = self.planner.plan(obs, self.cur_s, self.cur_d, math.tan(rel_heading), max(self.cur_vs, 0.0))

        msg = OTWpntArray()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.last_switch_time = TimeMsg(sec=0, nanosec=0)
        msg.side_switch = False
        if res.ok:
            msg.ot_side = res.side
            msg.ot_line = 'adam_fallback' if res.fallback else 'adam'
            for k in range(len(res.idx)):
                wp = Wpnt()
                wp.id = k
                wp.s_m = float(res.s[k]); wp.d_m = float(res.d[k])
                wp.x_m = float(res.x[k]); wp.y_m = float(res.y[k])
                wp.d_left = float(res.d_left[k]); wp.d_right = float(res.d_right[k])
                wp.psi_rad = float(res.psi[k]); wp.kappa_radpm = float(res.kappa[k])
                wp.vx_mps = float(res.v[k]); wp.ax_mps2 = 0.0
                msg.wpnts.append(wp)
        self.ot_pub.publish(msg)
        self._publish_markers(res)
        if self.measuring:
            self.lat_pub.publish(Float32(data=float(time.perf_counter() - t0)))

    # ----------------------------------------------------------------- markers
    def _line(self, mid, xs, ys, rgba, width, ns):
        m = Marker()
        m.header.frame_id = 'map'
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns = ns; m.id = mid; m.type = Marker.LINE_STRIP; m.action = Marker.ADD
        m.scale.x = width
        m.color.r, m.color.g, m.color.b, m.color.a = rgba
        m.pose.orientation.w = 1.0
        m.points = [Point(x=float(a), y=float(b), z=0.05) for a, b in zip(xs, ys)]
        return m

    def _publish_markers(self, res):
        arr = MarkerArray()
        clear = Marker(); clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        if res.ok:
            tr = self.track
            arr.markers.append(self._line(0, res.x, res.y,
                                          (1.0, 0.3, 0.0, 1.0) if res.fallback else (0.0, 1.0, 0.3, 1.0),
                                          0.06, 'adam_path'))
            if bool(self.get_parameter('debug_candidates').value):
                k = 1
                for c in res.candidates[:60]:
                    if c.s is None or c is res.chosen:
                        continue
                    psi = tr.psi[c.idx]
                    xs = tr.x[c.idx] - c.d * np.sin(psi); ys = tr.y[c.idx] + c.d * np.cos(psi)
                    col = (0.6, 0.6, 0.6, 0.35) if c.ok else (1.0, 0.0, 0.0, 0.15)
                    arr.markers.append(self._line(k, xs, ys, col, 0.015, 'adam_candidates'))
                    k += 1
            for j, w in enumerate(res.waypoints):
                s_abs = (self.cur_s + w.s_mid) % tr.length
                i = int(tr.index(s_abs))
                m = Marker()
                m.header.frame_id = 'map'; m.ns = 'adam_waypoints'; m.id = j
                m.type = Marker.SPHERE; m.action = Marker.ADD
                m.scale.x = m.scale.y = m.scale.z = 0.12
                m.color.r, m.color.g, m.color.b, m.color.a = (0.2, 0.4, 1.0, 0.9)
                m.pose.position.x = float(tr.x[i] - w.d * math.sin(tr.psi[i]))
                m.pose.position.y = float(tr.y[i] + w.d * math.cos(tr.psi[i]))
                m.pose.orientation.w = 1.0
                arr.markers.append(m)
        self.mrk_pub.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = AdamPlannerNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
