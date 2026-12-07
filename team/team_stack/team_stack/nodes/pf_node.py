"""ROS2 node: particle-filter localisation.

Subscribes : /scan (LaserScan), odom_topic (Odometry, only the twist is used),
             /initialpose (optional re-initialisation from RViz "2D Pose Estimate")
Publishes  : /team/pf/odom (Odometry, frame 'map'): PF pose + odometry twist,
             pose covariance = particle spread
             /team/pf/particles (PoseArray, 5 Hz) for RViz
"""
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from team_stack.common.occupancy import OccMap
from team_stack.common.track import Track
from team_stack.localization.pf import ParticleFilter
from team_stack.nodes.common_io import (declare_map_params, params_with_prefix,
                                        quat_to_yaw, yaw_to_quat)

PF_DEFAULTS = dict(n_particles=1200, n_init=6000, n_beams=72, max_range=12.0,
                   laser_offset=0.27, sigma_hit=0.10, squash=1.0 / 2.2,
                   a_trans=0.10, a_lat=0.05, a_rot=0.15, slip_model=True)


class PFNode(Node):
    def __init__(self):
        super().__init__('team_pf')
        yaml_path, wp_path, key = declare_map_params(self)
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('odom_topic', '/state_estimation/odom')
        self.declare_parameter('out_topic', '/team/pf/odom')
        prm = params_with_prefix(self, 'pf', PF_DEFAULTS)

        self.map = OccMap(yaml_path)
        self.track = Track.from_json(wp_path, key)
        self.pf = ParticleFilter(self.map, prm)
        self.pf.init_on_track(self.track)       # global localisation along the track
        self.get_logger().info(f'map {yaml_path}, race line {self.track.length:.1f} m, '
                               f'{len(self.pf.x)} particles spread along the track')

        self.twist = (0.0, 0.0, 0.0)
        self.last_odom_t = None
        self.pub = self.create_publisher(Odometry, self.get_parameter('out_topic').value, 10)
        self.pub_parts = self.create_publisher(PoseArray, '/team/pf/particles', 1)
        self.create_subscription(LaserScan, self.get_parameter('scan_topic').value,
                                 self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, self.get_parameter('odom_topic').value,
                                 self.on_odom, 20)
        self.create_subscription(PoseWithCovarianceStamped, '/initialpose', self.on_init, 1)
        self.create_timer(0.2, self.pub_particles)
        self.n_upd, self.t_upd = 0, 0.0

    @staticmethod
    def _stamp_s(msg):
        return msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec

    def on_odom(self, msg):
        t = self._stamp_s(msg)
        if t == 0.0:   # unstamped odometry: fall back to the node clock
            t = self.get_clock().now().nanoseconds * 1e-9
            msg.header.stamp = self.get_clock().now().to_msg()
        vx = msg.twist.twist.linear.x
        vy = msg.twist.twist.linear.y
        wz = msg.twist.twist.angular.z
        if self.last_odom_t is not None:
            dt = t - self.last_odom_t
            if 0.0 < dt < 0.2:
                self.pf.predict(vx, vy, wz, dt)
        self.last_odom_t = t
        self.twist = (vx, vy, wz)
        self.publish(msg.header.stamp)

    def on_scan(self, msg):
        t0 = time.perf_counter()
        self.pf.update(np.asarray(msg.ranges, float), msg.angle_min, msg.angle_increment)
        self.t_upd += time.perf_counter() - t0
        self.n_upd += 1
        if self.n_upd % 400 == 0:
            x, y, th, std = self.pf.estimate()
            self.get_logger().info(f'PF update {1000 * self.t_upd / self.n_upd:.1f} ms avg, '
                                   f'spread {std:.3f} m, {len(self.pf.x)} particles')

    def on_init(self, msg):
        p = msg.pose.pose
        self.pf.init_pose(p.position.x, p.position.y, quat_to_yaw(p.orientation))
        self.get_logger().info('PF re-initialised from /initialpose')

    def publish(self, stamp):
        if not self.pf.initialized:
            return
        x, y, th, std = self.pf.estimate()
        o = Odometry()
        o.header.stamp = stamp
        o.header.frame_id = 'map'
        o.child_frame_id = 'team_base_link'
        o.pose.pose.position.x = float(x)
        o.pose.pose.position.y = float(y)
        o.pose.pose.orientation = yaw_to_quat(th)
        cov = [0.0] * 36
        cov[0] = cov[7] = float(std ** 2)
        cov[35] = float(np.var(self.pf.th)) if len(self.pf.th) else 0.0
        # converged flag for the other nodes: small spread and tracking particle count
        cov[14] = 0.0 if self.pf.converged() else 1.0
        o.pose.covariance = cov
        o.twist.twist.linear.x = float(self.twist[0])
        o.twist.twist.linear.y = float(self.twist[1])
        o.twist.twist.angular.z = float(self.twist[2])
        self.pub.publish(o)

    def pub_particles(self):
        if not self.pf.initialized:
            return
        pa = PoseArray()
        pa.header.stamp = self.get_clock().now().to_msg()
        pa.header.frame_id = 'map'
        step = max(1, len(self.pf.x) // 300)
        for x, y, th in zip(self.pf.x[::step], self.pf.y[::step], self.pf.th[::step]):
            ps = Pose()
            ps.position.x, ps.position.y = float(x), float(y)
            ps.orientation = yaw_to_quat(th)
            pa.poses.append(ps)
        self.pub_parts.publish(pa)


def main():
    rclpy.init()
    node = PFNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
