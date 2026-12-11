# MIT License

# Copyright (c) 2020 Hongrui Zheng, Corey Walsh

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the 'Software'), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED 'AS IS', WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# ros2 python
import rclpy
from rclpy.node import Node

# libraries
import numpy as np
import range_libc
import time
from threading import Lock
from particle_filter import utils as Utils

import math

# TF
# import tf.transformations
# import tf
from tf2_ros import TransformBroadcaster
import tf_transformations

# messages
from std_msgs.msg import String, Header, Float32MultiArray
from sensor_msgs.msg import LaserScan, Joy
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point, Pose, PoseStamped, PoseArray, Quaternion, PolygonStamped, Polygon, Point32, PoseWithCovarianceStamped, PointStamped, TransformStamped
from nav_msgs.msg import Odometry
from nav_msgs.srv import GetMap

'''
These flags indicate several variants of the sensor model. Only one of them is used at a time.
'''
VAR_NO_EVAL_SENSOR_MODEL = 0
VAR_CALC_RANGE_MANY_EVAL_SENSOR = 1
VAR_REPEAT_ANGLES_EVAL_SENSOR = 2
VAR_REPEAT_ANGLES_EVAL_SENSOR_ONE_SHOT = 3
VAR_RADIAL_CDDT_OPTIMIZATIONS = 4


class ParticleFiler(Node):
    '''
    This class implements Monte Carlo Localization based on odometry and a laser scanner.
    '''

    def __init__(self):
        super().__init__('particle_filter')

        # declare parameters
        self.declare_parameter('angle_step')
        self.declare_parameter('max_particles')
        self.declare_parameter('max_viz_particles')
        self.declare_parameter('squash_factor')
        self.declare_parameter('max_range')
        self.declare_parameter('theta_discretization')
        self.declare_parameter('range_method')
        self.declare_parameter('rangelib_variant')
        self.declare_parameter('fine_timing')
        self.declare_parameter('publish_odom')
        self.declare_parameter('viz')
        self.declare_parameter('z_short')
        self.declare_parameter('z_max')
        self.declare_parameter('z_rand')
        self.declare_parameter('z_hit')
        self.declare_parameter('sigma_hit')
        self.declare_parameter('adaptive_motion_enabled')
        self.declare_parameter('motion_dispersion_x')
        self.declare_parameter('motion_dispersion_y')
        self.declare_parameter('motion_dispersion_theta')
        self.declare_parameter('motion_base_x')
        self.declare_parameter('motion_base_y')
        self.declare_parameter('motion_base_theta')
        self.declare_parameter('motion_k_x_dist')
        self.declare_parameter('motion_k_y_dist')
        self.declare_parameter('motion_k_y_turn')
        self.declare_parameter('motion_k_theta_dist')
        self.declare_parameter('motion_k_theta_turn')
        self.declare_parameter('motion_max_x')
        self.declare_parameter('motion_max_y')
        self.declare_parameter('motion_max_theta')
        self.declare_parameter('scan_topic')
        self.declare_parameter('odometry_topic')

        # parameters
        self.ANGLE_STEP           = self.get_parameter('angle_step').value
        self.MAX_PARTICLES        = self.get_parameter('max_particles').value
        self.MAX_VIZ_PARTICLES    = self.get_parameter('max_viz_particles').value
        self.INV_SQUASH_FACTOR    = 1.0 / self.get_parameter('squash_factor').value
        self.MAX_RANGE_METERS     = self.get_parameter('max_range').value
        self.THETA_DISCRETIZATION = self.get_parameter('theta_discretization').value
        self.WHICH_RM             = self.get_parameter('range_method').value
        self.RANGELIB_VAR         = self.get_parameter('rangelib_variant').value
        self.SHOW_FINE_TIMING     = self.get_parameter('fine_timing').value
        self.PUBLISH_ODOM         = self.get_parameter('publish_odom').value
        self.DO_VIZ               = self.get_parameter('viz').value

        # sensor model constants
        self.Z_SHORT   = self.get_parameter('z_short').value
        self.Z_MAX     = self.get_parameter('z_max').value
        self.Z_RAND    = self.get_parameter('z_rand').value
        self.Z_HIT     = self.get_parameter('z_hit').value
        self.SIGMA_HIT = self.get_parameter('sigma_hit').value

        # motion model constants
        self.MOTION_DISPERSION_X     = self.get_parameter('motion_dispersion_x').value
        self.MOTION_DISPERSION_Y     = self.get_parameter('motion_dispersion_y').value
        self.MOTION_DISPERSION_THETA = self.get_parameter('motion_dispersion_theta').value

        # motion model adaptive noise
        self.ADAPTIVE_MOTION_ENABLED = self.get_parameter('adaptive_motion_enabled').value
        self.MOTION_BASE_X = self.get_parameter('motion_base_x').value
        self.MOTION_BASE_Y = self.get_parameter('motion_base_y').value
        self.MOTION_BASE_THETA = self.get_parameter('motion_base_theta').value
        self.MOTION_K_X_DIST = self.get_parameter('motion_k_x_dist').value
        self.MOTION_K_Y_DIST = self.get_parameter('motion_k_y_dist').value
        self.MOTION_K_Y_TURN = self.get_parameter('motion_k_y_turn').value
        self.MOTION_K_THETA_DIST = self.get_parameter('motion_k_theta_dist').value
        self.MOTION_K_THETA_TURN = self.get_parameter('motion_k_theta_turn').value
        self.MOTION_MAX_X = self.get_parameter('motion_max_x').value
        self.MOTION_MAX_Y = self.get_parameter('motion_max_y').value
        self.MOTION_MAX_THETA = self.get_parameter('motion_max_theta').value
        
        # various data containers used in the MCL algorithm
        self.MAX_RANGE_PX = None
        self.odometry_data = np.array([0.0, 0.0, 0.0])
        self.laser = None
        self.iters = 0
        self.map_info = None
        self.map_initialized = False
        self.lidar_initialized = False
        self.odom_initialized = False
        self.last_pose = None
        self.laser_angles = None
        self.downsampled_angles = None
        self.range_method = None
        self.last_time = None
        self.last_stamp = None
        self.first_sensor_update = True
        self.state_lock = Lock()

        self.last_sensor_success = False


        # LiDAR 비정상 측정값 처리용
        self.valid_lidar_angles = None
        self.scan_geometry = None
        self.MIN_VALID_BEAMS = 40
        self.POS_INF_AS_MAX_RANGE = False

        # 유효 파티클 검증
        self.last_valid_particle_ratio = None


        # 위치 추정 신뢰도 판단 기준
        self.CONF_POS_HIGH = 0.05
        self.CONF_POS_LOW = 0.15

        self.CONF_YAW_HIGH = np.deg2rad(2.0)
        self.CONF_YAW_LOW = np.deg2rad(5.0)

        self.CONF_SCAN_TOLERANCE = 0.30
        self.CONF_SCAN_HIGH = 0.85
        self.CONF_SCAN_LOW = 0.60

        self.CONF_VALID_HIGH = 0.95
        self.CONF_MAX_SCAN_AGE = 0.15
        self.CONF_REQUIRED_SCANS = 3

        # LiDAR 관측 식별 및 수신 시각
        self.confidence_scan_stamp = None
        self.confidence_scan_received_at = None
        self.confidence_range_cap = self.MAX_RANGE_METERS

        # 신뢰도 초기화
        self.reset_localization_confidence()

        # Beam Rejection
        self.BEAM_REJECTION_ENABLED = True
        self.BR_SHORT_THRESHOLD = 0.35
        self.BR_MAX_REJECT_RATIO = 0.35
        self.BR_MIN_VALID_RATIO = 0.90
        self.BR_MIN_REMAIN_AGREEMENT = 0.85

        # Beam Rejection 결과
        self.last_rejected_beams = 0
        self.last_beam_rejection_ratio = 0.0

        # adaptive particle count
        # MAX_PARTICLES는 변경하지 않음
        self.APC_ENABLED = True
        self.APC_MIN_PARTICLES = max(1, int(np.ceil(self.MAX_PARTICLES * 0.70)))
        self.APC_MEDIUM_PARTICLES = max(1, int(np.ceil(self.MAX_PARTICLES * 0.85)))
        self.APC_REQUIRED_SCANS = 20


        # 재배치 직후 Odometry 방향각 불연속 검출
        self.YAW_JUMP_CHECK_DURATION = 0.5
        self.YAW_JUMP_MAX_RATE = np.deg2rad(600.0)
        self.YAW_JUMP_TOLERANCE = np.deg2rad(10.0)

        self.yaw_jump_check_until = 0.0
        self.last_odom_yaw_rate = None

        # 재배치 후 신규 LiDAR 관측 대기
        self.RESET_SCAN_WAIT = 0.04
        self.RESET_NO_JUMP_WAIT = 0.07
        self.RESET_REQUIRED_ODOM = 2

        self.reset_wait_until = 0.0
        self.reset_scan_after_ns = None

        self.reset_yaw_jump_seen = False
        self.reset_stable_odom_count = 0


        # 위치 추정 지연 보상
        self.LATENCY_COMPENSATION_ENABLED = True
        self.LATENCY_COMPENSATION_MAX_DT = 0.07
        self.last_output_stamp_ns = None


        # cache this to avoid memory allocation in motion model
        self.local_deltas = np.zeros((self.MAX_PARTICLES, 3))

        # cache this for the sensor model computation
        self.queries = None
        self.ranges = None
        self.tiled_angles = None
        self.sensor_model_table = None

        # particle poses and weights
        self.inferred_pose = None
        self.particle_indices = np.arange(self.MAX_PARTICLES)
        self.particles = np.zeros((self.MAX_PARTICLES, 3))
        self.weights = np.ones(self.MAX_PARTICLES) / float(self.MAX_PARTICLES)

        # initialize the state
        self.smoothing = Utils.CircularArray(10)
        self.timer = Utils.Timer(10)
        # map service client
        self.map_client = self.create_client(GetMap, '/map_server/map')
        self.get_omap()
        self.precompute_sensor_model()
        self.initialize_global()

        # keep track of speed from input odom
        self.current_speed = 0.0

        # Pub Subs
        # these topics are for visualization
        self.pose_pub = self.create_publisher(PoseStamped, '/pf/viz/inferred_pose', 1)
        self.particle_pub = self.create_publisher(PoseArray, '/pf/viz/particles', 1)
        self.pub_fake_scan = self.create_publisher(LaserScan, '/pf/viz/fake_scan', 1)
        self.rect_pub = self.create_publisher(PolygonStamped, '/pf/viz/poly1', 1)

        if self.PUBLISH_ODOM:
            self.odom_pub = self.create_publisher(Odometry, '/pf/pose/odom', 1)

        # these topics are for coordinate space things
        self.pub_tf = TransformBroadcaster(self)

        # these topics are to receive data from the racecar
        self.laser_sub = self.create_subscription(
            LaserScan,
            self.get_parameter('scan_topic').value,
            self.lidarCB,
            1)
        self.odom_sub = self.create_subscription(
            Odometry,
            self.get_parameter('odometry_topic').value,
            self.odomCB,
            1)
        self.pose_sub = self.create_subscription(
            PoseWithCovarianceStamped,
            '/initialpose',
            self.clicked_pose,
            1)
        self.click_sub = self.create_subscription(
            PointStamped,
            '/clicked_point',
            self.clicked_pose,
            1)
        self.joy_sub = self.create_subscription(
            Joy,
            '/joy',
            self.reset_pose,
            1)

        self.get_logger().info('Finished initializing, waiting on messages...')

    def get_omap(self):
        '''
        Fetch the occupancy grid map from the map_server instance, and initialize the correct
        RangeLibc method. Also stores a matrix which indicates the permissible region of the map
        '''

        while not self.map_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Get map service not available, waiting...')
        req = GetMap.Request()
        future = self.map_client.call_async(req)
        rclpy.spin_until_future_complete(self, future)
        map_msg = future.result().map
        self.map_info = map_msg.info

        oMap = range_libc.PyOMap(map_msg)
        self.MAX_RANGE_PX = int(self.MAX_RANGE_METERS / self.map_info.resolution)

        # initialize range method
        self.get_logger().info('Initializing range method: ' + self.WHICH_RM)
        if self.WHICH_RM == 'bl':
            self.range_method = range_libc.PyBresenhamsLine(oMap, self.MAX_RANGE_PX)
        elif 'cddt' in self.WHICH_RM:
            self.range_method = range_libc.PyCDDTCast(oMap, self.MAX_RANGE_PX, self.THETA_DISCRETIZATION)
            if self.WHICH_RM == 'pcddt':
                self.get_logger().info('Pruning...')
                self.range_method.prune()
        elif self.WHICH_RM == 'rm':
            self.range_method = range_libc.PyRayMarching(oMap, self.MAX_RANGE_PX)
        elif self.WHICH_RM == 'rmgpu':
            self.range_method = range_libc.PyRayMarchingGPU(oMap, self.MAX_RANGE_PX)
        elif self.WHICH_RM == 'glt':
            self.range_method = range_libc.PyGiantLUTCast(oMap, self.MAX_RANGE_PX, self.THETA_DISCRETIZATION)
        self.get_logger().info('Done loading map')

         # 0: permissible, -1: unmapped, 100: blocked
        array_255 = np.array(map_msg.data).reshape((map_msg.info.height, map_msg.info.width))

        # 0: not permissible, 1: permissible
        self.permissible_region = np.zeros_like(array_255, dtype=bool)
        self.permissible_region[array_255==0] = 1
        self.map_initialized = True

    def publish_tf(self, pose, stamp=None):
        ''' Publish a tf for the car. This tells ROS where the car is with respect to the map. '''
        if stamp == None:
            stamp = self.get_clock().now().to_msg()

        t = TransformStamped()
        # header
        t.header.stamp = stamp
        t.header.frame_id = 'map'
        t.child_frame_id = 'laser'
        # translation
        t.transform.translation.x = pose[0]
        t.transform.translation.y = pose[1]
        t.transform.translation.z = 0.0
        q = tf_transformations.quaternion_from_euler(0., 0., pose[2])
        # rotation
        t.transform.rotation.x = q[0]
        t.transform.rotation.y = q[1]
        t.transform.rotation.z = q[2]
        t.transform.rotation.w = q[3]
        self.pub_tf.sendTransform(t)
        # also publish odometry to facilitate getting the localization pose
        if self.PUBLISH_ODOM:
            odom = Odometry()
            odom.header.stamp = self.get_clock().now().to_msg()
            odom.header.frame_id = 'map'
            odom.pose.pose.position.x = pose[0]
            odom.pose.pose.position.y = pose[1]
            odom.pose.pose.orientation = Utils.angle_to_quaternion(pose[2])
            cov_mat = np.cov(self.particles, rowvar=False, ddof=0, aweights=self.weights).flatten()
            odom.pose.covariance[:cov_mat.shape[0]] = cov_mat
            odom.twist.twist.linear.x = self.current_speed
            self.odom_pub.publish(odom)
        
        return

    def visualize(self):
        '''
        Publish various visualization messages.
        '''
        if not self.DO_VIZ:
            return
        

        if (self.pose_pub.get_subscription_count() > 0 and isinstance(self.inferred_pose, np.ndarray)):
            # 동적 지연 보상 및 위치 예측
            prediction = self.compensate_latency(self.inferred_pose)

            # 지연 보상 성공 시 예측 위치 사용
            if prediction is not None:
                output_pose, output_stamp = prediction

            # 지연 보상 불가능 시 기존 추정 위치 사용
            else:
                output_pose = self.inferred_pose
                output_stamp = self.last_stamp

            # Timestamp를 나노초 단위로 변환
            stamp_ns = (output_stamp.sec * 1_000_000_000 + output_stamp.nanosec)

            # 중복 및 역순 Timestamp 발행 방지
            if (self.last_output_stamp_ns is None or stamp_ns > self.last_output_stamp_ns):
                ps = PoseStamped()
                ps.header.stamp = output_stamp
                ps.header.frame_id = 'map'

                ps.pose.position.x = float(output_pose[0])
                ps.pose.position.y = float(output_pose[1])
                ps.pose.orientation = Utils.angle_to_quaternion(output_pose[2])

                self.pose_pub.publish(ps)

                # 마지막 발행 Timestamp 갱신
                self.last_output_stamp_ns = stamp_ns


        if self.particle_pub.get_subscription_count() > 0:
            # publish a downsampled version of the particle distribution to avoid a lot of latency
            n = len(self.particles)
            if n > self.MAX_VIZ_PARTICLES:
                # randomly downsample particles
                proposal_indices = np.random.choice(n, self.MAX_VIZ_PARTICLES, p=self.weights)
                # proposal_indices = np.random.choice(self.particle_indices, self.MAX_VIZ_PARTICLES)
                self.publish_particles(self.particles[proposal_indices,:])
            else:
                self.publish_particles(self.particles)

        if self.pub_fake_scan.get_subscription_count() > 0 and isinstance(self.ranges, np.ndarray):
            # generate the scan from the point of view of the inferred position for visualization
            self.viz_queries[:,0] = self.inferred_pose[0]
            self.viz_queries[:,1] = self.inferred_pose[1]
            self.viz_queries[:,2] = self.downsampled_angles + self.inferred_pose[2]
            self.range_method.calc_range_many(self.viz_queries, self.viz_ranges)
            self.publish_scan(self.downsampled_angles, self.viz_ranges)

    def publish_particles(self, particles):
        # publish the given particles as a PoseArray object
        pa = PoseArray()
        pa.header.stamp = self.get_clock().now().to_msg()
        pa.header.frame_id = 'map'
        pa.poses = Utils.particles_to_poses(particles)
        self.particle_pub.publish(pa)

    def publish_scan(self, angles, ranges):
        # publish the given angels and ranges as a laser scan message
        ls = LaserScan()
        ls.header.stamp = self.last_stamp
        ls.header.frame_id = 'laser'
        # code fix: numpy float -> python float
        ls.angle_min = float(np.min(angles))
        ls.angle_max = float(np.max(angles))
        ls.angle_increment = float(np.abs(angles[0] - angles[1]))
        ls.range_min = 0.
        ls.range_max = float(np.max(ranges))
        ls.ranges = ranges.tolist()
        self.pub_fake_scan.publish(ls)


    def lidarCB(self, msg):

        r = np.array(msg.ranges[::self.ANGLE_STEP], dtype=np.float32)

        range_min = max(0.0, float(msg.range_min))
        range_max = float(msg.range_max)

        geometry = (len(msg.ranges), float(msg.angle_min), float(msg.angle_max), float(msg.angle_increment))

        # 비정상적인 스캔 정보 검사
        if (r.size < 2 or not np.all(np.isfinite(geometry[1:])) or geometry[3] == 0.0 
                or not np.isfinite(msg.range_min) or not np.isfinite(range_max) or range_max <= range_min):
            self.downsampled_ranges = np.empty(0, dtype=np.float32)
            self.valid_lidar_angles = np.empty(0, dtype=np.float32)
            return

        # 최초 수신 또는 LiDAR 설정 변경 시 각도 배열 생성
        if self.scan_geometry != geometry:
            self.laser_angles = (msg.angle_min + np.arange(len(msg.ranges)) * msg.angle_increment)
            self.downsampled_angles = np.copy(self.laser_angles[::self.ANGLE_STEP]).astype(np.float32)

            self.viz_queries = np.zeros((len(self.downsampled_angles), 3), dtype=np.float32)
            self.viz_ranges = np.zeros(len(self.downsampled_angles), dtype=np.float32)

            self.scan_geometry = geometry

            self.get_logger().info(f'LiDAR beams: {len(self.downsampled_angles)}')


        # PF에서 사용할 최대 거리
        cap = min(range_max, self.MAX_RANGE_METERS)

        # +Inf를 최대 거리 미검출로 사용할 경우
        if (self.POS_INF_AS_MAX_RANGE and range_max >= self.MAX_RANGE_METERS):
            r[np.isposinf(r)] = cap

        # 유효 측정값 검사
        valid = (np.isfinite(r) & (r >= range_min) & (r <= range_max))

        # 유효 거리 및 대응 각도 저장
        self.downsampled_ranges = np.ascontiguousarray(np.minimum(r[valid], cap), dtype=np.float32)
        self.valid_lidar_angles = np.ascontiguousarray(self.downsampled_angles[valid], dtype=np.float32)

        # 위치 추정 신뢰도 판단용 LiDAR 정보
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)

        if stamp != self.confidence_scan_stamp:
            self.confidence_scan_stamp = stamp
            self.confidence_scan_received_at = time.monotonic()

        self.confidence_range_cap = cap

        
        self.lidar_initialized = True


    def odomCB(self, msg):
        '''
        Store deltas between consecutive odometry messages in the coordinate space of the car.

        Odometry data is accumulated via dead reckoning, so it is very inaccurate on its own.
        '''
        position = np.array([
            msg.pose.pose.position.x,
            msg.pose.pose.position.y])

        orientation = Utils.quaternion_to_angle(msg.pose.pose.orientation)
        pose = np.array([position[0], position[1], orientation])
        self.current_speed = msg.twist.twist.linear.x

        # 현재 Odometry의 각속도
        yaw_rate = msg.twist.twist.angular.z
        # 재배치 직후인지 확인
        check_yaw_jump = (time.monotonic() < self.yaw_jump_check_until or self.reset_scan_after_ns is not None)

        if isinstance(self.last_pose, np.ndarray):
            # 기존 방향각 변화량
            delta_yaw = orientation - self.last_pose[2]

            # 재배치 직후에만 방향각 불연속 검사
            if check_yaw_jump and self.last_stamp is not None:

                # 비정상적인 Odometry 자세 검사
                if not np.all(np.isfinite(pose)):
                    self.reset_stable_odom_count = 0
                    return

                # 방향각 정규화
                delta_yaw = ((delta_yaw + np.pi) % (2 * np.pi) - np.pi)

                # Odometry 메시지 간 시간 간격
                dt = (msg.header.stamp.sec - self.last_stamp.sec + (msg.header.stamp.nanosec - self.last_stamp.nanosec) * 1e-9)

                # 중복 또는 역순 Timestamp 제외
                if not np.isfinite(dt) or dt <= 0.0:
                    self.reset_stable_odom_count = 0
                    return

                # 방향각 변화량의 허용 범위
                max_delta_yaw = max(self.YAW_JUMP_TOLERANCE, self.YAW_JUMP_MAX_RATE * dt)

                # 검사 1: 지나치게 큰 방향각 변화
                yaw_jump = abs(delta_yaw) > max_delta_yaw

                # 검사 2: 각속도 기반 예상 회전량과 비교
                yaw_error = np.nan
                predicted_yaw = np.nan

                if (self.last_odom_yaw_rate is not None and np.isfinite(self.last_odom_yaw_rate) and np.isfinite(yaw_rate)):
                    predicted_yaw = (0.5 * (self.last_odom_yaw_rate + yaw_rate) * dt)

                    yaw_error = abs((delta_yaw - predicted_yaw + np.pi) % (2 * np.pi) - np.pi)

                    if yaw_error > self.YAW_JUMP_TOLERANCE:
                        yaw_jump = True

                # 방향각 불연속 검출
                if yaw_jump:

                    self.get_logger().warning(
                        f'ODOM YAW JUMP | '
                        f'Dt: {dt * 1000:.2f} ms | '
                        f'Delta: {np.rad2deg(delta_yaw):.2f} deg | '
                        f'Predicted: {np.rad2deg(predicted_yaw):.2f} deg | '
                        f'Error: {np.rad2deg(yaw_error):.2f} deg'
                    )

                    # 비정상 이동량 폐기
                    self.odometry_data = np.zeros(3)

                    # 새로운 Odometry 기준점 설정
                    self.last_pose = pose
                    self.last_stamp = msg.header.stamp
                    self.last_odom_yaw_rate = yaw_rate

                    # 안정화 대기 중 불연속이 검출된 경우
                    if self.reset_scan_after_ns is not None:

                        self.reset_yaw_jump_seen = True
                        self.reset_stable_odom_count = 0

                        # 마지막 불연속 검출 이후의 Scan만 허용
                        self.reset_scan_after_ns = max(self.reset_scan_after_ns, self.get_clock().now().nanoseconds)

                    # 기존 위치 추정 신뢰도 초기화
                    self.last_valid_particle_ratio = None
                    self.reset_localization_confidence()

                    # 해당 회차 MCL 실행 방지
                    return

            # 기존 차량 지역 좌표계로 변환
            rot = Utils.rotation_matrix(-self.last_pose[2])

            delta = np.array([position - self.last_pose[0:2]]).transpose()

            local_delta = (rot * delta).transpose()

            self.odometry_data = np.array([local_delta[0, 0], local_delta[0, 1],delta_yaw])

            self.last_pose = pose
            self.last_stamp = msg.header.stamp
            self.last_odom_yaw_rate = yaw_rate
            self.odom_initialized = True

            # 안정화 대기 중 정상 Odometry 수신
            if self.reset_scan_after_ns is not None:
                if np.isfinite(yaw_rate):
                    self.reset_stable_odom_count += 1
                else:
                    self.reset_stable_odom_count = 0

        else:
            self.get_logger().info('...Received first Odometry message')

            self.last_pose = pose
            self.last_stamp = msg.header.stamp
            self.last_odom_yaw_rate = yaw_rate


        # this topic is slower than lidar, so update every time we receive a message
        self.update()

    def reset_pose(self, msg):
        '''
        Receive joy messages from joy node and initialize the particle distribution with last inferred_pose.
        '''
        reset_button_idx = 9   # options button
        if msg.buttons[reset_button_idx] == 1 and isinstance(self.inferred_pose, np.ndarray):
            self.get_logger().info('RESET POSE')
            self.get_logger().info(str([self.inferred_pose[0], self.inferred_pose[1]]))
            self.state_lock.acquire()
            self.particles = np.empty((self.MAX_PARTICLES, 3))
            self.weights = np.ones(self.MAX_PARTICLES) / float(self.MAX_PARTICLES)
            self.particles[:,0] = self.inferred_pose[0] + np.random.normal(loc=0.0,scale=0.5,size=self.MAX_PARTICLES)
            self.particles[:,1] = self.inferred_pose[1] + np.random.normal(loc=0.0,scale=0.5,size=self.MAX_PARTICLES)
            self.particles[:,2] = self.inferred_pose[2] + np.random.normal(loc=0.0,scale=0.4,size=self.MAX_PARTICLES)

            self.last_valid_particle_ratio = None
            self.reset_localization_confidence()

            self.state_lock.release()
    
    def clicked_pose(self, msg):
        '''
        Receive pose messages from RViz and initialize the particle distribution in response.
        '''
        if isinstance(msg, PointStamped):
            self.initialize_global()
        elif isinstance(msg, PoseWithCovarianceStamped):
            self.initialize_particles_pose(msg.pose.pose)

    def initialize_particles_pose(self, pose):
        '''
        Initialize particles in the general region of the provided pose.
        '''
        self.get_logger().info('SETTING POSE')
        self.get_logger().info(str([pose.position.x, pose.position.y]))
        self.state_lock.acquire()
        self.particles = np.empty((self.MAX_PARTICLES, 3))
        self.weights = np.ones(self.MAX_PARTICLES) / float(self.MAX_PARTICLES)
        self.particles[:,0] = pose.position.x + np.random.normal(loc=0.0,scale=0.5,size=self.MAX_PARTICLES)
        self.particles[:,1] = pose.position.y + np.random.normal(loc=0.0,scale=0.5,size=self.MAX_PARTICLES)
        self.particles[:,2] = Utils.quaternion_to_angle(pose.orientation) + np.random.normal(loc=0.0,scale=0.4,size=self.MAX_PARTICLES)

        self.last_valid_particle_ratio = None
        self.reset_localization_confidence()


        # 재배치 직후 방향각 불연속 검출 활성화
        self.yaw_jump_check_until = (time.monotonic() + self.YAW_JUMP_CHECK_DURATION)

        # 재배치 이전 LiDAR 관측 사용 방지
        self.reset_wait_until = (time.monotonic() + self.RESET_SCAN_WAIT)
        self.reset_scan_after_ns = (self.get_clock().now().nanoseconds + int(self.RESET_SCAN_WAIT * 1e9))

        self.reset_yaw_jump_seen = False
        self.reset_stable_odom_count = 0


        self.state_lock.release()

    def initialize_global(self):
        '''
        Spread the particle distribution over the permissible region of the state space.
        '''
        self.get_logger().info('GLOBAL INITIALIZATION')
        # randomize over grid coordinate space
        self.state_lock.acquire()
        permissible_x, permissible_y = np.where(self.permissible_region == 1)
        indices = np.random.randint(0, len(permissible_x), size=self.MAX_PARTICLES)

        permissible_states = np.zeros((self.MAX_PARTICLES,3))
        permissible_states[:,0] = permissible_y[indices]
        permissible_states[:,1] = permissible_x[indices]
        permissible_states[:,2] = np.random.random(self.MAX_PARTICLES) * np.pi * 2.0

        Utils.map_to_world(permissible_states, self.map_info)
        self.particles = permissible_states
        self.weights = np.full(self.MAX_PARTICLES, 1.0 / self.MAX_PARTICLES, dtype=np.float64)

        self.last_valid_particle_ratio = None
        self.reset_localization_confidence()

        self.state_lock.release()

    def precompute_sensor_model(self):
        '''
        Generate and store a table which represents the sensor model. For each discrete computed
        range value, this provides the probability of measuring any (discrete) range.

        This table is indexed by the sensor model at runtime by discretizing the measurements
        and computed ranges from RangeLibc.
        '''
        self.get_logger().info('Precomputing sensor model')
        # sensor model constants
        z_short = self.Z_SHORT
        z_max   = self.Z_MAX
        z_rand  = self.Z_RAND
        z_hit   = self.Z_HIT
        sigma_hit = self.SIGMA_HIT
        
        table_width = int(self.MAX_RANGE_PX) + 1
        self.sensor_model_table = np.zeros((table_width,table_width))

        t = time.time()
        # d is the computed range from RangeLibc
        for d in range(table_width):
            norm = 0.0
            sum_unkown = 0.0
            # r is the observed range from the lidar unit
            for r in range(table_width):
                prob = 0.0
                z = float(r-d)
                # reflects from the intended object
                prob += z_hit * np.exp(-(z*z)/(2.0*sigma_hit*sigma_hit)) / (sigma_hit * np.sqrt(2.0*np.pi))

                # observed range is less than the predicted range - short reading
                if r < d:
                    prob += 2.0 * z_short * (d - r) / float(d)

                # erroneous max range measurement
                if int(r) == int(self.MAX_RANGE_PX):
                    prob += z_max

                # random measurement
                if r < int(self.MAX_RANGE_PX):
                    prob += z_rand * 1.0/float(self.MAX_RANGE_PX)

                norm += prob
                self.sensor_model_table[int(r),int(d)] = prob

            # normalize
            self.sensor_model_table[:,int(d)] /= norm

        # upload the sensor model to RangeLib for ultra fast resolution
        if self.RANGELIB_VAR > 0:
            self.range_method.set_sensor_model(self.sensor_model_table)


    def compute_motion_noise(self, action):
        distance = np.hypot(action[0], action[1])
        rotation = abs((action[2] + np.pi) % (2 * np.pi) - np.pi)

        sigma_x = self.MOTION_BASE_X + self.MOTION_K_X_DIST * distance
        sigma_y = self.MOTION_BASE_Y + self.MOTION_K_Y_DIST * distance + self.MOTION_K_Y_TURN * rotation
        sigma_theta = self.MOTION_BASE_THETA + self.MOTION_K_THETA_DIST * distance + self.MOTION_K_THETA_TURN * rotation

        return min(sigma_x, self.MOTION_MAX_X), min(sigma_y, self.MOTION_MAX_Y), min(sigma_theta, self.MOTION_MAX_THETA)
        

    def motion_model(self, proposal_dist, action):
        '''
        The motion model applies the odometry to the particle distribution. Since there the odometry
        data is inaccurate, the motion model mixes in gaussian noise to spread out the distribution.

        Vectorized motion model. Computing the motion model over all particles is thousands of times
        faster than doing it for each particle individually due to vectorization and reduction in
        function call overhead
        
        TODO this could be better, but it works for now
            - fixed random noise is not very realistic
            - ackermann model provides bad estimates at high speed
        '''
        # rotate the action into the coordinate space of each particle
        # t1 = time.time()

        n = len(proposal_dist)
        cosines = np.cos(proposal_dist[:,2])
        sines = np.sin(proposal_dist[:,2])

        if self.ADAPTIVE_MOTION_ENABLED:
            sx, sy, st = self.compute_motion_noise(action)

            local_x = action[0] + np.random.normal(0.0, sx, n)
            local_y = action[1] + np.random.normal(0.0, sy, n)
            local_theta = action[2] + np.random.normal(0.0, st, n)

            proposal_dist[:,0] += cosines * local_x - sines * local_y
            proposal_dist[:,1] += sines * local_x + cosines * local_y
            proposal_dist[:,2] += local_theta
            proposal_dist[:,2] = (proposal_dist[:,2] + np.pi) % (2 * np.pi) - np.pi
        else:
            self.local_deltas[:,0] = cosines*action[0] - sines*action[1]
            self.local_deltas[:,1] = sines*action[0] + cosines*action[1]
            self.local_deltas[:,2] = action[2]
        
            local_deltas = self.local_deltas[:n]
            proposal_dist[:,:] += self.local_deltas
            proposal_dist[:,0] += np.random.normal(loc=0.0,scale=self.MOTION_DISPERSION_X,size=n)
            proposal_dist[:,1] += np.random.normal(loc=0.0,scale=self.MOTION_DISPERSION_Y,size=n)
            proposal_dist[:,2] += np.random.normal(loc=0.0,scale=self.MOTION_DISPERSION_THETA,size=n)

    def valid_particle_mask(self, particles):
        # 일단 전부 무효 상태로 처리
        valid = np.zeros(len(particles), dtype=bool)

        # NaN, Inf가 없는 파티클의 인덱스
        finite_indices = np.flatnonzero(np.isfinite(particles).all(axis=1))

        if finite_indices.size == 0:
            return valid

        # 실제 좌표를 지도 좌표로 변환
        grid = particles[finite_indices].copy()

        with np.errstate(over='ignore', invalid='ignore'):
            Utils.world_to_map(grid, self.map_info)

        height, width = self.permissible_region.shape

        # 지도 내부에 존재하는지 검사
        inside = (np.isfinite(grid[:, :2]).all(axis=1)
                & (grid[:, 0] >= 0) & (grid[:, 0] < width) & (grid[:, 1] >= 0) & (grid[:, 1] < height))

        # 지도 내부의 파티클에 대해 점유 상태 검사
        if np.any(inside):
            cells = np.floor(grid[inside, :2]).astype(np.intp)
            valid[finite_indices[inside]] = (self.permissible_region[cells[:, 1],cells[:, 0]])

        return valid

    def sensor_model(self, proposal_dist, obs, weights, angles):
        '''
        This function computes a probablistic weight for each particle in the proposal distribution.
        These weights represent how probable each proposed (x,y,theta) pose is given the measured
        ranges from the lidar scanner.

        There are 4 different variants using various features of RangeLibc for demonstration purposes.
        - VAR_REPEAT_ANGLES_EVAL_SENSOR is the most stable, and is very fast.
        - VAR_NO_EVAL_SENSOR_MODEL directly indexes the precomputed sensor model. This is slow
                                   but it demonstrates what self.range_method.eval_sensor_model does
        - VAR_RADIAL_CDDT_OPTIMIZATIONS is only compatible with CDDT or PCDDT, it implments the radial
                                        optimizations to CDDT which simultaneously performs ray casting
                                        in two directions, reducing the amount of work by roughly a third
        '''
        
        num_rays = self.downsampled_angles.shape[0]
        # only allocate buffers once to avoid slowness
        if self.first_sensor_update:
            if self.RANGELIB_VAR <= 1:
                self.queries = np.zeros((num_rays*self.MAX_PARTICLES,3), dtype=np.float32)
            else:
                self.queries = np.zeros((self.MAX_PARTICLES,3), dtype=np.float32)

            self.ranges = np.zeros(num_rays*self.MAX_PARTICLES, dtype=np.float32)
            self.tiled_angles = np.tile(self.downsampled_angles, self.MAX_PARTICLES)
            self.first_sensor_update = False

        if self.RANGELIB_VAR == VAR_RADIAL_CDDT_OPTIMIZATIONS:
            if 'cddt' in self.WHICH_RM:
                self.queries[:,:] = proposal_dist[:,:]
                self.range_method.calc_range_many_radial_optimized(num_rays, self.downsampled_angles[0], self.downsampled_angles[-1], self.queries, self.ranges)

                # evaluate the sensor model
                self.range_method.eval_sensor_model(obs, self.ranges, self.weights, num_rays, self.MAX_PARTICLES)
                # apply the squash factor
                self.weights = np.power(self.weights, self.INV_SQUASH_FACTOR)
            else:
                self.get_logger().info('Cannot use radial optimizations with non-CDDT based methods, use rangelib_variant 2')
        elif self.RANGELIB_VAR == VAR_REPEAT_ANGLES_EVAL_SENSOR_ONE_SHOT:
            # log weight 계산으로 변경
            n = len(proposal_dist)
            self.queries[:n,:] = proposal_dist

            self.range_method.calc_range_repeat_angles_eval_log_sensor_model(self.queries[:n], angles, obs, weights)
            #np.power(self.weights, self.INV_SQUASH_FACTOR, self.weights)
            weights *= self.INV_SQUASH_FACTOR

        elif self.RANGELIB_VAR == VAR_REPEAT_ANGLES_EVAL_SENSOR:
            if self.SHOW_FINE_TIMING:
                t_start = time.time()
            # this version demonstrates what this would look like with coordinate space conversion pushed to rangelib
            self.queries[:,:] = proposal_dist[:,:]
            if self.SHOW_FINE_TIMING:
                t_init = time.time()
            self.range_method.calc_range_repeat_angles(self.queries, self.downsampled_angles, self.ranges)
            if self.SHOW_FINE_TIMING:
                t_range = time.time()
            # evaluate the sensor model on the GPU
            self.range_method.eval_sensor_model(obs, self.ranges, self.weights, num_rays, self.MAX_PARTICLES)
            if self.SHOW_FINE_TIMING:
                t_eval = time.time()
            np.power(self.weights, self.INV_SQUASH_FACTOR, self.weights)
            if self.SHOW_FINE_TIMING:
                t_squash = time.time()
                t_total = (t_squash - t_start) / 100.0

            if self.SHOW_FINE_TIMING and self.iters % 10 == 0:
                self.get_logger().info(str(['sensor_model: init: ', np.round((t_init-t_start)/t_total, 2), 'range:', np.round((t_range-t_init)/t_total, 2), \
                      'eval:', np.round((t_eval-t_range)/t_total, 2), 'squash:', np.round((t_squash-t_eval)/t_total, 2)]))
        elif self.RANGELIB_VAR == VAR_CALC_RANGE_MANY_EVAL_SENSOR:
            # this version demonstrates what this would look like with coordinate space conversion pushed to rangelib
            # this part is inefficient since it requires a lot of effort to construct this redundant array
            self.queries[:,0] = np.repeat(proposal_dist[:,0], num_rays)
            self.queries[:,1] = np.repeat(proposal_dist[:,1], num_rays)
            self.queries[:,2] = np.repeat(proposal_dist[:,2], num_rays)
            self.queries[:,2] += self.tiled_angles

            self.range_method.calc_range_many(self.queries, self.ranges)

            # evaluate the sensor model on the GPU
            self.range_method.eval_sensor_model(obs, self.ranges, self.weights, num_rays, self.MAX_PARTICLES)
            np.power(self.weights, self.INV_SQUASH_FACTOR, self.weights)
        elif self.RANGELIB_VAR == VAR_NO_EVAL_SENSOR_MODEL:
            # this version directly uses the sensor model in Python, at a significant computational cost
            self.queries[:,0] = np.repeat(proposal_dist[:,0], num_rays)
            self.queries[:,1] = np.repeat(proposal_dist[:,1], num_rays)
            self.queries[:,2] = np.repeat(proposal_dist[:,2], num_rays)
            self.queries[:,2] += self.tiled_angles

            # compute the ranges for all the particles in a single functon call
            self.range_method.calc_range_many(self.queries, self.ranges)

            # resolve the sensor model by discretizing and indexing into the precomputed table
            obs /= float(self.map_info.resolution)
            ranges = self.ranges / float(self.map_info.resolution)
            obs[obs > self.MAX_RANGE_PX] = self.MAX_RANGE_PX
            ranges[ranges > self.MAX_RANGE_PX] = self.MAX_RANGE_PX

            intobs = np.rint(obs).astype(np.uint16)
            intrng = np.rint(ranges).astype(np.uint16)

            # compute the weight for each particle
            for i in range(self.MAX_PARTICLES):
                weight = np.product(self.sensor_model_table[intobs,intrng[i*num_rays:(i+1)*num_rays]])
                weight = np.power(weight, self.INV_SQUASH_FACTOR)
                weights[i] = weight
        else:
            self.get_logger().info('PLEASE SET rangelib_variant PARAM to 0-4')

    def adaptive_particle_count(self):
        current_n = len(self.particles)

        if not self.APC_ENABLED:
            return self.MAX_PARTICLES

        # 이전 PF 갱신에서 처리한 LiDAR 관측 확인
        stamp = self.last_confidence_scan_stamp
        new_scan = (stamp is not None and stamp != self.apc_last_scan_stamp)

        self.apc_last_scan_stamp = stamp

        # Sensor Model 실패 시 or 신뢰도 LOW
        if (not self.last_sensor_success or self.localization_confidence == 'LOW'):
            self.apc_high_count = 0
            return self.MAX_PARTICLES

        # LiDAR 관측 최신성 검사
        if self.confidence_scan_received_at is None:
            self.apc_high_count = 0
            return self.MAX_PARTICLES

        scan_age = (time.monotonic() - self.confidence_scan_received_at)

        if scan_age > self.CONF_MAX_SCAN_AGE:
            self.apc_high_count = 0
            return self.MAX_PARTICLES

        # 높은 신뢰도가 지속되는 경우
        if self.localization_confidence == 'HIGH':
            if new_scan:
                self.apc_high_count = min(self.apc_high_count + 1,self.APC_REQUIRED_SCANS)

            if self.apc_high_count >= self.APC_REQUIRED_SCANS:
                return self.APC_MIN_PARTICLES

            return current_n

        # 중간 신뢰도
        self.apc_high_count = 0

        if self.localization_confidence == 'MEDIUM':
            return max(current_n, self.APC_MEDIUM_PARTICLES)

        return self.MAX_PARTICLES

    def systematic_resample(self, weights, n=None):
        if n is None:
            n = len(weights)

        cumulative = np.cumsum(weights)
        cumulative[-1] = 1.0

        positions = (np.random.random() + np.arange(n)) / n
        indices = np.searchsorted(cumulative, positions, side='right')
        return indices

    def normalize_log_weights(self, log_weights):
        finite = np.isfinite(log_weights)

        if not np.any(finite):
            return None

        max_log = np.max(log_weights[finite])

        weights = np.zeros(len(log_weights),dtype=np.float64)
        weights[finite] = np.exp(log_weights[finite] - max_log)
        weight_sum = np.sum(weights)

        if not np.isfinite(weight_sum) or weight_sum <= 0.0:
            return None

        weights /= weight_sum

        return weights

    def MCL(self, a, o, angles):
        '''
        Performs one step of Monte Carlo Localization.
            1. resample particle distribution to form the proposal distribution
            2. apply the motion model
            3. apply the sensor model
            4. normalize particle weights

        This is in the critical path of code execution, so it is optimized for speed.
        '''
        if self.SHOW_FINE_TIMING:
            t = time.time()


        # draw the proposal distribution from the old particles
        #proposal_indices = np.random.choice(self.particle_indices, self.MAX_PARTICLES, p=self.weights)
        # Adaptive Particle Count 적용
        target_n = self.adaptive_particle_count()
        proposal_indices = self.systematic_resample(self.weights, target_n)

        proposal_distribution = self.particles[proposal_indices,:]
        if self.SHOW_FINE_TIMING:
            t_propose = time.time()

        # compute the motion model to update the proposal distribution
        self.motion_model(proposal_distribution, a)
        if self.SHOW_FINE_TIMING:
            t_motion = time.time()

        # 유효 파티클 검사
        valid = self.valid_particle_mask(proposal_distribution)
        n_valid = np.count_nonzero(valid)
        n_total = len(proposal_distribution)

        self.last_valid_particle_ratio = n_valid / n_total

        if n_valid == 0:
            self.get_logger().warning('ALL proposed particles are invalid')
            self.last_sensor_success = False
            return False

        # Beam Rejection
        sensor_o, sensor_angles = self.beam_rejection(a, o, angles)

        # compute the sensor model
        # log weight으로 변경
        if n_valid == n_total:
            log_weights = np.empty(len(proposal_distribution),dtype=np.float64)
            self.sensor_model(proposal_distribution, sensor_o, log_weights, sensor_angles)
        else:
            log_weights = np.full(n_total, -np.inf, dtype=np.float64)
            valid_log_weights = np.empty(n_valid, dtype=np.float64)

            self.sensor_model(proposal_distribution[valid], sensor_o, valid_log_weights, sensor_angles)

            log_weights[valid] = valid_log_weights

        if self.SHOW_FINE_TIMING:
            t_sensor = time.time()

        # normalize log weights
        # log weight으로 변경
        normalized_weights = self.normalize_log_weights(log_weights)

        if normalized_weights is None:
            self.get_logger().warning('Invalid log weights.')

            self.weights = np.zeros(n_total, dtype=np.float64)
            self.weights[valid] = 1.0 / n_valid

            self.last_sensor_success = False

        else:
            self.weights = normalized_weights
            self.last_sensor_success = True
        
        if n_valid < n_total:
            proposal_distribution[~valid] = proposal_distribution[np.flatnonzero(valid)[0]]

        if self.SHOW_FINE_TIMING:
            t_norm = time.time()

        # normalize_log_weights()에 역할 위임
        # -------------------- normalize weights (robust) --------------------
        # (a) 비정상 값 치환
        #   - NaN/Inf -> 0 으로 (일단 버리되 아래서 바닥값 더해줌)
        #np.nan_to_num(self.weights, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        # (b) 음수 방지 (수치오차로 음수 튀는 경우)
        #np.maximum(self.weights, 0.0, out=self.weights)

        # (c) 전부 0 이면 균등 분포로 리셋
        #wsum = float(np.sum(self.weights))
        #if not np.isfinite(wsum) or wsum <= 0.0:
        #    self.get_logger().warn('Weight sum invalid (nan/inf/zero). Resetting to uniform.')
        #    self.weights.fill(1.0 / self.MAX_PARTICLES)
        #else:
        # (d) 작은 바닥값을 더해 디바이드바이제로/언더플로우 완화
        #     epsilon은 파티클 수에 따라 작게 설정
        #    eps = 1e-12
        #    self.weights += eps
        #    self.weights /= np.sum(self.weights)
        # ----------------------------------------------------------------------

        if self.SHOW_FINE_TIMING:
            t_norm = time.time()
            t_total = (t_norm - t) / 100.0

        if self.SHOW_FINE_TIMING and self.iters % 10 == 0:
            self.get_logger().info(str([
                'MCL: propose:', np.round((t_propose - t) / t_total, 2),
                'motion:', np.round((t_motion - t_propose) / t_total, 2),
                'sensor:', np.round((t_sensor - t_motion) / t_total, 2),
                'norm:',   np.round((t_norm - t_sensor) / t_total, 2)
            ]))

        # save the particles
        self.particles = proposal_distribution

        return True
    
    def motion_only_update(self, action):
        proposal_distribution = self.particles.copy()

        self.motion_model(proposal_distribution, action)

        valid = self.valid_particle_mask(proposal_distribution)

        n_valid = np.count_nonzero(valid)
        n_total = len(proposal_distribution)

        self.last_valid_particle_ratio = n_valid / n_total
        self.last_sensor_success = False

        # 기존 가중치를 유지하되 무효 파티클 제외
        weights = self.weights.copy()
        weights[~valid] = 0.0
        weight_sum = np.sum(weights)

        # 유효한 것이 없는 경우
        if not np.isfinite(weight_sum) or weight_sum <= 0.0:
            self.get_logger().warning('No valid weighted particles in motion update.')
            return False

        weights /= weight_sum

        # 무효 좌표 처리
        if n_valid < n_total:
            proposal_distribution[~valid] = proposal_distribution[np.flatnonzero(valid)[0]]

        self.particles = proposal_distribution
        self.weights = weights

        return True

    def expected_pose(self):
        # returns the expected value of the pose given the particle distribution
        pose = np.dot(self.particles.transpose(), self.weights)
        theta = self.particles[:,2]

        sin_sum = np.dot(np.sin(theta), self.weights)
        cos_sum = np.dot(np.cos(theta), self.weights)

        pose[2] = np.arctan2(sin_sum, cos_sum)

        return pose

    def predict_scan_ranges(self, pose, angles):
        n_beams = len(angles)

        if n_beams == 0:
            return None

        # 추정 위치 및 각도 검증
        if not np.all(np.isfinite(pose)) or not np.all(np.isfinite(angles)):
            return None

        if not self.valid_particle_mask(pose.reshape(1, 3))[0]:
            return None

        # Beam별 탐색 위치 및 방향 설정
        queries = np.empty((n_beams, 3), dtype=np.float32)
        queries[:, 0] = pose[0]
        queries[:, 1] = pose[1]
        queries[:, 2] = pose[2] + angles

        # 지도 기반 예상 거리 계산
        predicted_ranges = np.empty(n_beams, dtype=np.float32)
        self.range_method.calc_range_many(queries, predicted_ranges)

        # 예상 거리 검증
        if not np.all(np.isfinite(predicted_ranges)) or np.any(predicted_ranges < 0.0):
            return None

        # 최대 측정 거리 제한
        np.minimum(predicted_ranges, self.confidence_range_cap, out=predicted_ranges)

        return predicted_ranges

    def calculate_scan_agreement(self, pose, observation, angles):
        # 유효 LiDAR Beam 확인
        n_beams = len(observation)

        if n_beams < self.MIN_VALID_BEAMS:
            return np.nan, np.nan

        if n_beams != len(angles):
            return np.nan, np.nan

        # 지도 기반 예상 거리 계산
        predicted_ranges = self.predict_scan_ranges(pose, angles)

        if predicted_ranges is None:
            return np.nan, np.nan

        # 실제 거리와 예상 거리의 차이
        errors = np.abs(observation - predicted_ranges)

        # 허용 오차 이내의 Beam 비율
        agreement = np.count_nonzero(errors <= self.CONF_SCAN_TOLERANCE) / n_beams

        # 거리 오차의 중앙값
        median_error = float(np.median(errors))

        return float(agreement), median_error


    def beam_rejection(self, action, observation, angles):
        # 활성화 조건 검사
        if not self.BEAM_REJECTION_ENABLED:
            return observation, angles

        if self.RANGELIB_VAR != VAR_REPEAT_ANGLES_EVAL_SENSOR_ONE_SHOT:
            return observation, angles

        if self.localization_confidence not in ('HIGH', 'MEDIUM'):
            return observation, angles

        if not self.last_sensor_success:
            return observation, angles

        # 위치 추정 안정성 검사
        if self.last_valid_particle_ratio is None:
            return observation, angles

        if not np.all(np.isfinite([self.position_std, self.yaw_std, self.scan_agreement, self.last_valid_particle_ratio])):
            return observation, angles

        if (self.position_std > self.CONF_POS_HIGH or self.yaw_std > self.CONF_YAW_HIGH
                or self.scan_agreement < self.CONF_SCAN_LOW or self.last_valid_particle_ratio < self.BR_MIN_VALID_RATIO):
            return observation, angles

        # LiDAR 관측 최신성 검사
        if self.confidence_scan_received_at is None:
            return observation, angles

        scan_age = (time.monotonic() - self.confidence_scan_received_at)

        if scan_age > self.CONF_MAX_SCAN_AGE:
            return observation, angles

        # Beam 개수 검사
        n_beams = len(observation)

        if n_beams < self.MIN_VALID_BEAMS or n_beams != len(angles):
            return observation, angles

        # 대표 위치 계산
        pose = self.expected_pose()

        c = np.cos(pose[2])
        s = np.sin(pose[2])

        pose[0] += c * action[0] - s * action[1]
        pose[1] += s * action[0] + c * action[1]
        pose[2] += action[2]
        pose[2] = (pose[2] + np.pi) % (2 * np.pi) - np.pi

        # 지도 기반 예상 거리 계산
        predicted_ranges = self.predict_scan_ranges(pose, angles)

        if predicted_ranges is None:
            return observation, angles

        # 거리 차이 계산
        residuals = predicted_ranges - observation

        # 빔 제거 전 관측 일치도 확인
        matched = np.abs(residuals) <= self.CONF_SCAN_TOLERANCE

        if np.count_nonzero(matched) / n_beams < self.CONF_SCAN_LOW:
            return observation, angles

        # 제거할 Beam 선정
        reject = residuals > self.BR_SHORT_THRESHOLD

        n_rejected = np.count_nonzero(reject)

        if n_rejected == 0:
            return observation, angles

        # Beam 과제거 방지
        reject_ratio = n_rejected / n_beams
        n_remaining = n_beams - n_rejected

        if reject_ratio > self.BR_MAX_REJECT_RATIO or n_remaining < self.MIN_VALID_BEAMS:
            return observation, angles

        # 남은 Beam의 관측 일치도 확인
        keep = ~reject

        remaining_agreement = (np.count_nonzero(matched[keep]) / n_remaining)

        if remaining_agreement < self.BR_MIN_REMAIN_AGREEMENT:
            return observation, angles

        # Beam Rejection 결과 저장 및 거리와 각도 반환
        self.last_rejected_beams = n_rejected
        self.last_beam_rejection_ratio = reject_ratio

        return (np.ascontiguousarray(observation[keep], dtype=np.float32), np.ascontiguousarray(angles[keep], dtype=np.float32))


    def reset_localization_confidence(self):
        self.localization_confidence = 'LOW'

        self.position_std = np.nan
        self.yaw_std = np.nan
        self.scan_agreement = np.nan
        self.scan_median_error = np.nan
        self.confidence_scan_age = np.inf

        self.confidence_high_count = 0
        self.last_confidence_scan_stamp = self.confidence_scan_stamp

        self.last_rejected_beams = 0
        self.last_beam_rejection_ratio = 0.0

        self.apc_high_count = 0
        self.apc_last_scan_stamp = None

        self.last_sensor_success = False

    def update_localization_confidence(self, pose, observation, angles):
        # 새로운 LiDAR 관측인지 확인
        new_scan = (self.confidence_scan_stamp is not None
                and self.confidence_scan_stamp != self.last_confidence_scan_stamp)

        self.last_confidence_scan_stamp = self.confidence_scan_stamp

        # 위치 표준편차 계산
        dx = self.particles[:, 0] - pose[0]
        dy = self.particles[:, 1] - pose[1]

        self.position_std = float(np.sqrt(np.sum(self.weights * (dx**2 + dy**2))))

        # 방향각 표준편차 계산
        c = np.sum(self.weights * np.cos(self.particles[:, 2]))

        s = np.sum(self.weights * np.sin(self.particles[:, 2]))

        r = np.clip(np.hypot(c, s), 1e-12, 1.0)

        self.yaw_std = float(np.sqrt(-2.0 * np.log(r)))

        # LiDAR 관측 최신성 확인
        if self.confidence_scan_received_at is None:
            self.confidence_scan_age = np.inf
        else:
            self.confidence_scan_age = (time.monotonic() - self.confidence_scan_received_at)

        # 이전 관측 일치도 결과 제거
        self.scan_agreement = np.nan
        self.scan_median_error = np.nan

        # 갱신 성공 여부 확인
        if (not self.last_sensor_success or self.last_valid_particle_ratio is None
                or self.last_valid_particle_ratio <= 0.0 or self.confidence_scan_age > self.CONF_MAX_SCAN_AGE
                or not np.all(np.isfinite([self.position_std, self.yaw_std, self.last_valid_particle_ratio]))):
            self.localization_confidence = 'LOW'
            self.confidence_high_count = 0
            return

        # LiDAR 관측 일치도 계산
        self.scan_agreement, self.scan_median_error = (self.calculate_scan_agreement(pose, observation, angles))

        if not np.isfinite(self.scan_agreement):
            self.localization_confidence = 'LOW'
            self.confidence_high_count = 0
            return

        # 신뢰도가 높을 조건
        high = (self.position_std <= self.CONF_POS_HIGH and self.yaw_std <= self.CONF_YAW_HIGH
                and self.scan_agreement >= self.CONF_SCAN_HIGH and self.last_valid_particle_ratio >= self.CONF_VALID_HIGH)
        # 신뢰도가 낮을 조건
        low = (self.position_std > self.CONF_POS_LOW or self.yaw_std > self.CONF_YAW_LOW
                or self.scan_agreement < self.CONF_SCAN_LOW)

        # 최종 신뢰도 판단
        if low:
            self.localization_confidence = 'LOW'
            self.confidence_high_count = 0

        elif high:
            # 새로운 관측만 수렴 횟수에 포함
            if new_scan:
                self.confidence_high_count = min(self.confidence_high_count + 1, self.CONF_REQUIRED_SCANS)

            if self.confidence_high_count >= self.CONF_REQUIRED_SCANS:
                self.localization_confidence = 'HIGH'
            else:
                self.localization_confidence = 'MEDIUM'

        else:
            self.localization_confidence = 'MEDIUM'
            self.confidence_high_count = 0


    def predict_pose_ctrv(self, pose, speed, yaw_rate, dt):
        # 기존 추정 자세
        x, y, yaw = map(float, pose)

        # 예측 시간 동안의 방향각 변화
        delta_yaw = yaw_rate * dt
        half_yaw = delta_yaw * 0.5

        # 예측 시간 동안의 이동 거리
        distance = speed * dt

        # 회전으로 인한 실제 변위 보정
        if abs(half_yaw) > 1e-6:
            distance *= math.sin(half_yaw) / half_yaw

        # 이동 방향
        mid_yaw = yaw + half_yaw

        # 위치 예측
        predicted_x = x + distance * math.cos(mid_yaw)
        predicted_y = y + distance * math.sin(mid_yaw)

        # 방향각 예측 및 정규화
        predicted_yaw = ((yaw + delta_yaw + math.pi) % (2.0 * math.pi) - math.pi)

        return predicted_x, predicted_y, predicted_yaw

    def compensate_latency(self, pose):
        # 지연 보상 활성화 여부
        if not self.LATENCY_COMPENSATION_ENABLED:
            return None

        # Odometry 초기화 여부
        if self.last_stamp is None or self.last_odom_yaw_rate is None:
            return None

        # 재배치 안정화 중에는 지연 보상 금지
        if self.reset_scan_after_ns is not None:
            return None

        if time.monotonic() < self.yaw_jump_check_until:
            return None

        # 위치 추정 신뢰도 확인
        if self.localization_confidence == 'LOW':
            return None

        speed = float(self.current_speed)
        yaw_rate = float(self.last_odom_yaw_rate)

        # 비정상적인 센서값 및 추정값 검사
        if not all(math.isfinite(value) for value in (pose[0], pose[1], pose[2], speed, yaw_rate)):
            return None

        # Odometry Timestamp를 나노초 단위로 변환
        odom_ns = (self.last_stamp.sec * 1_000_000_000 + self.last_stamp.nanosec)

        # 현재 시각 조회
        now = self.get_clock().now()

        # 동적 지연 시간 계산
        dt = (now.nanoseconds - odom_ns) * 1e-9

        # 비정상적이거나 과도한 지연 제외
        if not (0.0 <= dt <= self.LATENCY_COMPENSATION_MAX_DT):
            return None

        # CTRV 기반 위치 예측
        predicted_pose = self.predict_pose_ctrv(pose, speed, yaw_rate, dt)

        return predicted_pose, now.to_msg()


    def update(self):
        '''
        Apply the MCL function to update particle filter state. 

        Ensures the state is correctly initialized, and acquires the state lock before proceeding.
        '''
        if self.lidar_initialized and self.odom_initialized and self.map_initialized:

            # 재배치 이후 새로운 LiDAR 관측 대기
            if self.reset_scan_after_ns is not None:
                self.odometry_data = np.zeros(3)
                now = time.monotonic()

                if now < self.reset_wait_until:
                    return

                required_scan_ns = self.reset_scan_after_ns

                # 불연속이 검출되지 않은 경우
                if not self.reset_yaw_jump_seen:

                    extra_wait = (self.RESET_NO_JUMP_WAIT - self.RESET_SCAN_WAIT)

                    if now < self.reset_wait_until + extra_wait:
                        return

                    required_scan_ns += int(extra_wait * 1e9)

                # 연속 정상 Odometry 확인
                if self.reset_stable_odom_count < self.RESET_REQUIRED_ODOM:
                    return

                # LiDAR Timestamp 확인
                if self.confidence_scan_stamp is None:
                    return

                scan_sec, scan_nanosec = self.confidence_scan_stamp
                scan_ns = scan_sec * 1000000000 + scan_nanosec

                if scan_ns <= required_scan_ns:
                    return

                # 유효 Beam 개수 확인
                if len(self.downsampled_ranges) < self.MIN_VALID_BEAMS:
                    return

                # LiDAR 관측 수신 경과 시간 확인
                if self.confidence_scan_received_at is None:
                    return

                if now - self.confidence_scan_received_at > self.CONF_MAX_SCAN_AGE:
                    return

                # 모든 안정화 조건 충족
                elapsed = (now - self.reset_wait_until + self.RESET_SCAN_WAIT)

                self.get_logger().info(
                    f'RESET SCAN READY | '
                    f'Wait: {elapsed * 1000:.2f} ms | '
                    f'Jump: {self.reset_yaw_jump_seen} | '
                    f'Stable Odom: {self.reset_stable_odom_count}'
                )

                self.reset_scan_after_ns = None


            if self.state_lock.locked():
                self.get_logger().info('Concurrency error avoided')
            else:
                self.state_lock.acquire()
                self.timer.tick()
                self.iters += 1

                t1 = time.time()
                observation = self.downsampled_ranges
                angles = self.valid_lidar_angles

                action = np.copy(self.odometry_data)
                self.odometry_data = np.zeros(3)

                # 재배치 디버깅용
                #debug_yaw = (time.monotonic() < self.yaw_jump_check_until)
                #if debug_yaw:
                #    yaw_before = self.expected_pose()[2]

                # Beam Rejection 결과 초기화
                self.last_rejected_beams = 0
                self.last_beam_rejection_ratio = 0.0

                # run the MCL update algorithm
                if len(observation) >= self.MIN_VALID_BEAMS:
                    updated = self.MCL(action, observation, angles)
                else:
                    updated = self.motion_only_update(action)

                if not updated:
                    self.reset_localization_confidence()
                    self.state_lock.release()
                    return

                # compute the expected value of the robot pose
                self.inferred_pose = self.expected_pose()

                # 재배치 디버깅용
                #if debug_yaw:
                #    yaw_change = ((self.inferred_pose[2] - yaw_before + np.pi) % (2 * np.pi) - np.pi)
                #    self.get_logger().info(
                #        f'YAW TRACE | '
                #        f'Before: {np.rad2deg(yaw_before):.2f} deg | '
                #        f'Action: {np.rad2deg(action[2]):.2f} deg | '
                #        f'After: {np.rad2deg(self.inferred_pose[2]):.2f} deg | '
                #        f'Change: {np.rad2deg(yaw_change):.2f} deg | '
                #        f'Scan stamp: {self.confidence_scan_stamp}'
                #    )

                # 위치 추정 신뢰도 확인
                self.update_localization_confidence(self.inferred_pose, observation, angles)


                # 위치 추정 신뢰도 및 Beam Rejection 실시간 로그
                #if self.iters % 10 == 0:
                #    self.get_logger().info(
                #        f'Confidence: {self.localization_confidence} | '
                #        f'Pos std: {self.position_std:.4f} m | '
                #        f'Yaw std: {np.rad2deg(self.yaw_std):.3f} deg | '
                #        f'Scan: {self.scan_agreement * 100:.2f}% | '
                #        f'Median: {self.scan_median_error:.3f} m | '
                #        f'Valid: {self.last_valid_particle_ratio * 100:.2f}% | '
                #        f'Age: {self.confidence_scan_age * 1000:.1f} ms | '
                #        f'Count: {self.confidence_high_count} | '
                #        f'Sensor: {self.last_sensor_success} | '
                #        f'Rejected: {self.last_rejected_beams}/{len(observation)} '
                #        f'({self.last_beam_rejection_ratio * 100:.2f}%)'
                #        f'Particles: {len(self.particles)}/{self.MAX_PARTICLES} | '
                #        f'APC Count: {self.apc_high_count}'
                #    )

                # laser to base_link
                self.inferred_pose[0] = self.inferred_pose[0] - 0.27 * np.cos(self.inferred_pose[2])
                self.inferred_pose[1] = self.inferred_pose[1] - 0.27 * np.sin(self.inferred_pose[2])
                self.state_lock.release()
                t2 = time.time()

                # publish transformation frame based on inferred pose
                self.publish_tf(self.inferred_pose, self.last_stamp)

                # this is for tracking particle filter speed
                ips = 1.0 / (t2 - t1)
                self.smoothing.append(ips)
                if self.iters % 10 == 0:
                    # self.get_logger().info(str(['iters per sec:', int(self.timer.fps()), ' possible:', int(self.smoothing.mean())]))
                    pass

                self.visualize()

# import argparse
# import sys
# parser = argparse.ArgumentParser(description='Particle filter.')
# parser.add_argument('--config', help='Path to yaml file containing config parameters. Helpful for calling node directly with Python for profiling.')

# def load_params_from_yaml(fp):
#     from yaml import load
#     with open(fp, 'r') as infile:
#         yaml_data = load(infile)
#         for param in yaml_data:
#             print 'param:', param, ':', yaml_data[param]
#             rospy.set_param('~'+param, yaml_data[param])

# # this function can be used to generate flame graphs easily
# def make_flamegraph(filterx=None):
#     import flamegraph, os
#     perf_log_path = os.path.join(os.path.dirname(__file__), '../tmp/perf.log')
#     flamegraph.start_profile_thread(fd=open(perf_log_path, 'w'),
#                                     filter=filterx,
#                                     interval=0.001)

def main(args=None):
    rclpy.init(args=args)
    pf = ParticleFiler()
    rclpy.spin(pf)

if __name__ == '__main__':
    main()

# if __name__=='__main__':
#     rospy.init_node('particle_filter')

#     args,_ = parser.parse_known_args()
#     if args.config:
#         load_params_from_yaml(args.config)

#     # make_flamegraph(r'update')

#     pf = ParticleFiler()
#     rospy.spin()
