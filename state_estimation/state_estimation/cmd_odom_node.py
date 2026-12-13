#!/usr/bin/env python3
"""cmd_odom_node — 구동 명령 기반 오도미터 (시뮬레이터 GT 속도 /car_state/odom_GT 대체)

실차의 VESC 오도미터는 모터 회전수로 속도를 구한다. 시뮬레이터에는 그런 센서 토픽이 없어서
강사 배포 EKF 설정은 /car_state/odom_GT(실제 속도)를 대신 썼다. 이 노드는 GT를 쓰지 않고
두 가지를 합쳐 속도를 추정한다.
  1) IMU 종방향 가속도(/vesc/sensors/imu/raw)를 적분 -> 실제 가감속·충돌·막힘을 바로 반영
  2) 속도 명령(/drive) + 차량 구동 모델(F1TENTH 차량 파라미터) -> IMU 적분의 느린 누적 오차를 보정
     (상보 필터: v' = a_imu + k (v_model - v))
각속도는 EKF가 IMU에서 직접 받는다.

입력: /vesc/sensors/imu/raw, /drive, /initialpose (수동 재배치 시 속도 0으로)
출력: /car_state/cmd_odom (nav_msgs/Odometry, twist.linear.x = 추정 속도)
"""
import math

import rclpy
from rclpy.node import Node
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import PoseWithCovarianceStamped
from sensor_msgs.msg import Imu
from nav_msgs.msg import Odometry


class CmdOdomNode(Node):
    # __init__ 함수는 양윤서 담당
    def __init__(self):
        super().__init__('cmd_odom_node')
        # 차량 구동 파라미터 (F1TENTH 차량 기본값: 최대 가속 9.51 m/s², 속도 범위 -5~20 m/s)
        self.a_max = float(self.declare_parameter('a_max', 9.51).value)
        self.v_max = float(self.declare_parameter('v_max', 20.0).value)
        self.v_min = float(self.declare_parameter('v_min', -5.0).value)
        self.v_switch = float(self.declare_parameter('v_switch', 7.319).value)
        self.rate = float(self.declare_parameter('rate', 100.0).value)
        # 시뮬레이터 한 스텝 시간 [s]: IMU는 스텝마다 새 시각으로 나오므로, 모델은 스텝 단위로 적분
        self.sim_dt = float(self.declare_parameter('sim_dt', 0.01).value)
        self.cmd_timeout = float(self.declare_parameter('cmd_timeout', 0.5).value)
        self.out_topic = str(self.declare_parameter('out_topic', '/car_state/cmd_odom').value)
        self.frame_id = str(self.declare_parameter('frame_id', 'odom').value)
        self.child_frame_id = str(self.declare_parameter('child_frame_id', 'car_state/base_link').value)

        # 명령 모델 쪽으로 당기는 세기 [1/s] (작을수록 IMU 적분을 더 믿음)
        self.k_model = float(self.declare_parameter('k_model', 0.2).value)
        # 모델 상태를 측정 속도 쪽으로 당기는 세기 [1/s] (충돌·막힘 뒤 모델이 따로 놀지 않게)
        self.k_sync = float(self.declare_parameter('k_sync', 1.0).value)

        self.v = 0.0            # 출력 속도 (IMU 적분 + 모델 보정) [m/s]
        self.v_model = 0.0      # 명령 기반 모델 속도 [m/s]
        self.imu_stamp = None   # 마지막 IMU 시각 (같은 시뮬레이션 스텝 중복 제거)
        self.v_cmd = 0.0        # 마지막 속도 명령
        self.t_cmd = None       # 마지막 명령 시각
        self.t_last = self.get_clock().now()

        self.create_subscription(AckermannDriveStamped, '/drive', self.drive_cb, 10)
        self.create_subscription(Imu, '/vesc/sensors/imu/raw', self.imu_cb, 50)
        self.create_subscription(PoseWithCovarianceStamped, '/initialpose', self.reset_cb, 10)
        self.pub = self.create_publisher(Odometry, self.out_topic, 10)
        self.create_timer(1.0 / self.rate, self.step)
        self.get_logger().info(f'cmd_odom_node: /drive -> {self.out_topic} (GT 미사용)')

    # drive_cb 함수는 양윤서 담당
    def drive_cb(self, msg):
        self.v_cmd = float(msg.drive.speed)
        self.t_cmd = self.get_clock().now()

    # reset_cb 함수는 양윤서 담당: 2D Pose Estimate로 차를 다시 놓으면 정지 상태에서 시작
    def reset_cb(self, _msg):
        self.v = 0.0
        self.v_model = 0.0
        self.imu_stamp = None
        self.v_cmd = 0.0
        self.t_cmd = None

    # imu_cb 함수는 양윤서 담당: 새 IMU 측정마다 종방향 가속도를 적분하고 모델 쪽으로 조금 당김
    def imu_cb(self, msg):
        st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.imu_stamp is None:
            self.imu_stamp = st
            return
        dt = st - self.imu_stamp
        if dt <= 0.0:
            return                      # 같은 스텝의 중복 메시지
        self.imu_stamp = st
        if dt > 0.1:
            dt = 0.01
        v_cmd = self.current_cmd()
        # 모델: 지난 IMU 이후 지나간 시뮬레이션 스텝 수만큼 sim_dt 단위로 적분
        n = max(1, min(10, int(round(dt / self.sim_dt))))
        for _ in range(2 * n):
            self.v_model += self.accel(self.v_model, v_cmd) * (self.sim_dt / 2.0)
        ax = float(msg.linear_acceleration.x)
        if not math.isfinite(ax):
            ax = 0.0
        self.v += ax * dt + self.k_model * (self.v_model - self.v) * dt
        self.v_model += self.k_sync * (self.v - self.v_model) * dt
        self.v = max(self.v_min, min(self.v_max, self.v))

    # current_cmd 함수는 양윤서 담당: 명령이 끊기면 정지로 본다
    def current_cmd(self):
        if self.t_cmd is None:
            return 0.0
        if (self.get_clock().now() - self.t_cmd).nanoseconds * 1e-9 > self.cmd_timeout:
            return 0.0
        return self.v_cmd

    # accel 함수는 양윤서 담당: 속도 명령을 따라가는 구동 모델 (명령과 현재 속도 차이에 비례, 한계 적용)
    def accel(self, v, v_cmd):
        dv = v_cmd - v
        if v > 0.0:
            kp = 10.0 * self.a_max / self.v_max if dv > 0 else 10.0 * self.a_max / (-self.v_min)
        else:
            kp = 2.0 * self.a_max / self.v_max if dv > 0 else 2.0 * self.a_max / (-self.v_min)
        a = kp * dv
        pos_lim = self.a_max * self.v_switch / v if v > self.v_switch else self.a_max
        if (v <= self.v_min and a <= 0.0) or (v >= self.v_max and a >= 0.0):
            return 0.0
        return max(-self.a_max, min(pos_lim, a))

    # step 함수는 양윤서 담당
    def step(self):
        now = self.get_clock().now()
        dt = (now - self.t_last).nanoseconds * 1e-9
        self.t_last = now
        if dt <= 0.0 or dt > 0.2:
            dt = 1.0 / self.rate
        if self.imu_stamp is None:
            # IMU가 아직 없으면 명령 모델만으로 (실시간 기준) 적분
            v_cmd = self.current_cmd()
            h = dt / 4.0
            for _ in range(4):
                self.v_model += self.accel(self.v_model, v_cmd) * h
            self.v_model = max(self.v_min, min(self.v_max, self.v_model))
            self.v = self.v_model

        odom = Odometry()
        odom.header.stamp = now.to_msg()
        odom.header.frame_id = self.frame_id
        odom.child_frame_id = self.child_frame_id
        odom.twist.twist.linear.x = self.v
        odom.twist.twist.linear.y = 0.0
        cov = [0.0] * 36
        cov[0] = 0.05     # vx 분산 (모델 오차)
        cov[7] = 0.05     # vy
        cov[35] = 0.1
        odom.twist.covariance = cov
        self.pub.publish(odom)


def main():
    rclpy.init()
    node = CmdOdomNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

