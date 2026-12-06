import rclpy
import numpy as np
import math
from rclpy.node import Node
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from f110_msgs.msg import WpntArray

class MPCNode(Node):
    def __init__(self):
        super().__init__('mpc_node')
        self.N = 10
        self.DT = 0.05
        self.L = 0.33
        self.max_steer = 0.4
        self.max_accel = 3.0
        self.max_speed = 8.0
        self.x = None
        self.y = None
        self.yaw = None
        self.v = None
        self.wpnts = None

        self.create_subscription(PoseStamped, '/car_state/pose', self.pose_cb, 10)
        self.create_subscription(Odometry, '/car_state/odom', self.odom_cb, 10)
        self.create_subscription(WpntArray, '/local_waypoints', self.wpnts_cb, 10)

        self.drive_pub = self.create_publisher(AckermannDriveStamped, '/drive', 10)

        self.create_timer(self.DT, self.control_loop)

    def pose_cb(self, msg):
        self.x = msg.pose.position.x
        self.y = msg.pose.position.y
        
        q = msg.pose.orientation
        self.yaw = math.atan2(2*(q.w * q.z + q.x * q.y), 1 - 2*(q.y**2 + q.z**2))

    def odom_cb(self, msg):
        self.v = msg.twist.twist.linear.x

    def wpnts_cb(self, msg):
        self.wpnts = msg.wpnts

    def control_loop(self):
        if self.x is None or self.v is None or self.wpnts is None:
            return
        else:
            self.get_logger().info(f"x={self.x:.2f} y={self.y:.2f} v={self.v:.2f} wpnts={len(self.wpnts)}")

        msg = AckermannDriveStamped()
        msg.drive.steering_angle = 0.0
        msg.drive.speed = 1.0
        self.drive_pub.publish(msg)


def main():
    rclpy.init()

    node = MPCNode()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__=='__main__':
    main()
