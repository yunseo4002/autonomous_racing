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
    
    # pose_cb 함수는 티무르 담당
    def pose_cb(self, msg):
        self.x = msg.pose.position.x
        self.y = msg.pose.position.y
        
        q = msg.pose.orientation
        self.yaw = math.atan2(2*(q.w * q.z + q.x * q.y), 1 - 2*(q.y**2 + q.z**2))
    
    # odom_cb 함수는 티무르 담당
    def odom_cb(self, msg):
        self.v = msg.twist.twist.linear.x

    # wpnts_cb 함수는 티무르 담당
    def wpnts_cb(self, msg):
        self.wpnts = msg.wpnts

    # get_reference 함수는 티무르 담당
    def get_reference(self):
        xs = np.array([w.x_m for w in self.wpnts])
        ys = np.array([w.y_m for w in self.wpnts])
        vs = np.array([w.vx_mps for w in self.wpnts])
        psis = np.array([w.psi_rad for w in self.wpnts])

        idx = int(np.argmin((xs - self.x)**2 + (ys - self.y)**2))
        ref = np.zeros((4, self.N + 1))

        pos = float(idx)
        for k in range(self.N + 1):
            ref[0, k] = xs[idx]
            ref[1, k] = ys[idx]
            ref[2, k] = vs[idx]
            ref[3, k] = psis[idx]

            pos += vs[idx] * self.DT / 0.1

            idx = min(int(round(pos)), len(xs) -1)

        for k in range(self.N + 1):
            while ref[3, k] - self.yaw > math.pi:
                ref[3, k] -= 2 * math.pi
            while ref[3, k] - self.yaw < -math.pi:
                ref[3, k] += 2 * math.pi
        return ref

    # control_loop 함수는 티무르 담당
    def control_loop(self):
        if self.x is None or self.v is None or self.wpnts is None:
            return
        else:
            ref = self.get_reference()
            self.get_logger().info(f"car=({self.x:.2f},{self.y:.2f}) "
                                   f"ref0=({ref[0,0]:.2f},{ref[1,0]:.2f}) "
                                   f"refN=({ref[0,-1]:.2f},{ref[1,-1]:.2f}) " 
                                   f"v={ref[2,0]:.2f}")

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
