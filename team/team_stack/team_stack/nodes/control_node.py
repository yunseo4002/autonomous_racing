"""ROS2 node: MPC path tracking.

Subscribes : /team/pf/odom (Odometry), /team/local_path (f110_msgs/WpntArray)
Publishes  : drive_topic (ackermann_msgs/AckermannDriveStamped), default /drive
The car stays still (speed 0) until the particle filter has converged and a path exists.
"""
import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from f110_msgs.msg import WpntArray
from nav_msgs.msg import Odometry
from rclpy.node import Node

from team_stack.control.mpc import PathMPC
from team_stack.nodes.common_io import params_with_prefix, quat_to_yaw

MPC_DEFAULTS = dict(N=20, dt=0.04, wheelbase=0.3302, max_steer=0.4189, tau=0.06,
                    q_ey=12.0, q_epsi=3.0, q_term=4.0, r_u=0.2, r_du=25.0, latency=0.03,
                    speed_preview=0.12, ey_slowdown=0.3, v_max=15.0, accel_boost=3.0,
                    a_fric=14.0, long_min_share=0.15, decel_max=7.0, brake_gain=19.0,
                    k_int=0.5, int_leak=0.995, int_max=0.3, a_lat_ctrl=30.0, understeer_grad=0.0028,
                    lr=0.17145, c_beta=0.01782)


class ControlNode(Node):
    def __init__(self):
        super().__init__('team_control')
        self.declare_parameter('pose_topic', '/team/pf/odom')
        self.declare_parameter('drive_topic', '/drive')
        self.declare_parameter('rate_hz', 50.0)
        prm = params_with_prefix(self, 'mpc', MPC_DEFAULTS)
        prm['N'] = int(prm['N'])
        self.mpc = PathMPC(prm)
        self.dt = 1.0 / self.get_parameter('rate_hz').value
        self.odom = None
        self.path = None
        self.pub = self.create_publisher(AckermannDriveStamped,
                                         self.get_parameter('drive_topic').value, 10)
        self.create_subscription(Odometry, self.get_parameter('pose_topic').value,
                                 self.on_odom, 20)
        self.create_subscription(WpntArray, '/team/local_path', self.on_path, 10)
        self.create_timer(self.dt, self.step)

    def on_odom(self, msg):
        self.odom = msg

    def on_path(self, msg):
        if len(msg.wpnts) < 3:
            return
        w = msg.wpnts
        self.path = dict(x=np.array([p.x_m for p in w]), y=np.array([p.y_m for p in w]),
                         psi=np.array([p.psi_rad for p in w]),
                         kappa=np.array([p.kappa_radpm for p in w]),
                         v=np.array([p.vx_mps for p in w]))

    def step(self):
        cmd = AckermannDriveStamped()
        cmd.header.stamp = self.get_clock().now().to_msg()
        ready = (self.odom is not None and self.path is not None
                 and self.odom.pose.covariance[14] < 0.5)
        if ready:
            p = self.odom.pose.pose
            t = self.odom.twist.twist
            steer, v_cmd, _ = self.mpc.compute(p.position.x, p.position.y,
                                               quat_to_yaw(p.orientation), t.linear.x,
                                               self.path, dt_since=self.dt,
                                               yaw_rate=t.angular.z)
            cmd.drive.steering_angle = float(steer)
            cmd.drive.speed = float(max(v_cmd, 0.0))
        self.pub.publish(cmd)


def main():
    rclpy.init()
    node = ControlNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
