"""ROS2 node: LiDAR obstacle detection and tracking.

Subscribes : /scan (LaserScan), /team/pf/odom (Odometry from the particle filter)
Publishes  : /team/obstacles (f110_msgs/ObstacleArray, Frenet coordinates on the race line)
             /team/obstacles/markers (MarkerArray) for RViz
"""
import numpy as np
import rclpy
from f110_msgs.msg import Obstacle as ObstacleMsg
from f110_msgs.msg import ObstacleArray
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from visualization_msgs.msg import Marker, MarkerArray

from team_stack.common.occupancy import OccMap
from team_stack.common.track import Track
from team_stack.nodes.common_io import declare_map_params, params_with_prefix, quat_to_yaw
from team_stack.perception.detector import ObstacleDetector

DET_DEFAULTS = dict(laser_offset=0.27, max_range=10.0, wall_dist=0.22, track_margin=0.05,
                    min_points=3, max_size=0.7, shrink=0.1, assoc_dist=0.5,
                    confirm_hits=3, miss_limit=12)


class PerceptionNode(Node):
    def __init__(self):
        super().__init__('team_perception')
        yaml_path, wp_path, key = declare_map_params(self)
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('pose_topic', '/team/pf/odom')
        prm = params_with_prefix(self, 'det', DET_DEFAULTS)
        prm['min_points'] = int(prm['min_points'])
        prm['confirm_hits'] = int(prm['confirm_hits'])
        prm['miss_limit'] = int(prm['miss_limit'])
        self.map = OccMap(yaml_path)
        self.track = Track.from_json(wp_path, key)
        self.det = ObstacleDetector(self.map, self.track, prm)
        self.pose = None
        self.pub = self.create_publisher(ObstacleArray, '/team/obstacles', 10)
        self.pub_mk = self.create_publisher(MarkerArray, '/team/obstacles/markers', 1)
        self.create_subscription(Odometry, self.get_parameter('pose_topic').value,
                                 self.on_pose, 20)
        self.create_subscription(LaserScan, self.get_parameter('scan_topic').value,
                                 self.on_scan, qos_profile_sensor_data)

    def on_pose(self, msg):
        if msg.pose.covariance[14] > 0.5:      # particle filter not converged yet
            self.pose = None
            return
        p = msg.pose.pose
        self.pose = (p.position.x, p.position.y, quat_to_yaw(p.orientation))

    def on_scan(self, msg):
        if self.pose is None:
            return
        x, y, th = self.pose
        obs = self.det.update(np.asarray(msg.ranges, float), msg.angle_min,
                              msg.angle_increment, x, y, th)
        out = ObstacleArray()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = 'map'
        mk = MarkerArray()
        clear = Marker()
        clear.action = Marker.DELETEALL
        mk.markers.append(clear)
        for ob in obs:
            m = ObstacleMsg()
            m.id = int(ob.id)
            m.s_start, m.s_end = float(ob.s_start), float(ob.s_end)
            m.d_right, m.d_left = float(ob.d_lo), float(ob.d_hi)
            m.s_center, m.d_center = float(ob.s_center), float(ob.d_center)
            m.size = float(max(ob.s_hi - ob.s_lo, ob.d_hi - ob.d_lo))
            m.is_static = True
            m.is_visible = ob.misses == 0
            out.obstacles.append(m)
            cx, cy = self.track.to_cart(ob.s_center, ob.d_center)
            v = Marker()
            v.header = out.header
            v.ns, v.id, v.type, v.action = 'team_obstacles', int(ob.id), Marker.CUBE, Marker.ADD
            v.pose.position.x, v.pose.position.y, v.pose.position.z = float(cx), float(cy), 0.1
            v.pose.orientation.w = 1.0
            v.scale.x = v.scale.y = max(m.size, 0.1)
            v.scale.z = 0.2
            v.color.r, v.color.g, v.color.b, v.color.a = 1.0, 0.3, 0.0, 0.8
            mk.markers.append(v)
        self.pub.publish(out)
        self.pub_mk.publish(mk)


def main():
    rclpy.init()
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()
