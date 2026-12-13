import time
import rclpy
import cvxpy as cp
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
        self.N = 15
        self.DT = 0.1
        self.L = 0.33
        self.max_steer = 0.41
        self.max_accel = 4.0
        self.max_decel = 6.0
        self.max_speed = 9.0
        self.max_dsteer = 3.2
        self.avoid_scale = 0.8
        self.avoid_d = 0.1
        self.v_scale = 1.0
        self.last_delta = 0.0
        self.last_a = 0.0
        self.Q = np.diag([4.0, 4.0, 1.0, 4.0])
        self.Qf = self.Q
        self.Q_avoid = np.diag([4.0, 4.0, 0.5, 2.0])
        self.avoiding = False
        self.R = np.diag([0.01, 0.01])
        self.Rd = np.diag([0.01, 5.0])

        self.build_mpc()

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
        ds = np.array([abs(w.d_m) for w in self.wpnts])

        self.avoiding = ds.max() > self.avoid_d
        if ds.max() > self.avoid_d:
            scale = self.v_scale * self.avoid_scale
        else:
            scale = self.v_scale

        idx = int(np.argmin((xs - self.x)**2 + (ys - self.y)**2))
        ref = np.zeros((4, self.N + 1))

        # 기준점 전진은 실제 점 사이 거리(호 길이)로 한다 (이 부분 수정: 양윤서).
        # 회피 경로 점은 레이스라인 s 기준 0.1 m 간격이라, 코너 바깥으로 벗어난 구간에서는
        # 실제 간격이 0.1*(1+kappa*|d|) 로 길어진다. 인덱스*0.1 로 세면 기준점이 차보다 앞서 가서
        # MPC 가 회피 경로보다 먼저 코너 안쪽(장애물 쪽)으로 꺾었다. 레이스라인에서는 결과가 같다.
        seg = np.hypot(np.diff(xs), np.diff(ys))
        cum = np.concatenate(([0.0], np.cumsum(seg)))
        dist = cum[idx]
        for k in range(self.N + 1):
            ref[0, k] = xs[idx]
            ref[1, k] = ys[idx]
            ref[2, k] = vs[idx] * scale
            ref[3, k] = psis[idx]

            v_k = min(vs[idx] * scale, max(self.v, 1.0) + self.max_accel * k * self.DT)
            dist += v_k * self.DT

            j = int(np.searchsorted(cum, dist))
            if j >= len(xs):
                j = len(xs) - 1
            elif j > 0 and dist - cum[j - 1] < cum[j] - dist:
                j -= 1
            idx = j

        for k in range(self.N + 1):
            while ref[3, k] - self.yaw > math.pi:
                ref[3, k] -= 2 * math.pi
            while ref[3, k] - self.yaw < -math.pi:
                ref[3, k] += 2 * math.pi
        return ref
    
    # get_linear_model 함수는 티무르 담당
    def get_linear_model(self, v, phi):
        A = np.eye(4)
        B = np.zeros((4, 2))
        C = np.zeros(4)

        A[0, 2] = self.DT * math.cos(phi)
        A[0, 3] = self.DT * (-v * math.sin(phi))
        A[1, 2] = self.DT * math.sin(phi)
        A[1, 3] = self.DT * v * math.cos(phi)
        
        B[2, 0] = self.DT
        B[3, 1] = self.DT * v / self.L

        C[0] = self.DT * v * math.sin(phi) * phi
        C[1] = -self.DT * v * math.cos(phi) * phi

        return A, B, C

    # build_mpc 함수는 티무르 담당
    def build_mpc(self):
        self.z = cp.Variable((4, self.N + 1))
        self.u = cp.Variable((2, self.N))

        self.x0_p = cp.Parameter(4)
        self.ref_p = cp.Parameter((4, self.N + 1))
        self.delta_prev_p = cp.Parameter()
        self.A_p = [cp.Parameter((4, 4)) for _ in range(self.N)]
        self.B_p = [cp.Parameter((4, 2)) for _ in range(self.N)]
        self.C_p = [cp.Parameter(4) for _ in range(self.N)]
        
        cost = 0
        cost_avoid = 0
        constraints = []

        for k in range(self.N):
            cost += cp.quad_form(self.u[:, k], self.R)
            cost_avoid += cp.quad_form(self.u[:, k], self.R)

            if k != 0:
                cost += cp.quad_form(self.ref_p[:, k] - self.z[:, k], self.Q)
                cost_avoid += cp.quad_form(self.ref_p[:, k] - self.z[:, k], self.Q_avoid)
            
            constraints += [self.z[:, k + 1] == self.A_p[k] @ self.z[:, k] + self.B_p[k] @ self.u[:, k] + self.C_p[k]]

            if k < self.N - 1:
                cost += cp.quad_form(self.u[:, k + 1] - self.u[:, k], self.Rd)
                cost_avoid += cp.quad_form(self.u[:, k + 1] - self.u[:, k], self.Rd)
                constraints += [cp.abs(self.u[1, k + 1] - self.u[1, k]) <= self.max_dsteer * self.DT] 

        cost += cp.quad_form(self.ref_p[:, self.N] - self.z[:, self.N], self.Qf)
        cost_avoid += cp.quad_form(self.ref_p[:, self.N] - self.z[:, self.N], self.Q_avoid)
        
        constraints += [cp.abs(self.u[1, 0] - self.delta_prev_p) <= self.max_dsteer * self.DT]
        constraints += [self.z[:, 0] == self.x0_p]
        constraints += [self.u[0, :] <= self.max_accel]
        constraints += [self.u[0, :] >= -self.max_decel]
        constraints += [cp.abs(self.u[1, :]) <= self.max_steer]
        constraints += [cp.abs(self.z[2, :]) <= self.max_speed]

        self.prob = cp.Problem(cp.Minimize(cost), constraints)
        self.prob_avoid = cp.Problem(cp.Minimize(cost_avoid), constraints)

    # solve_mpc 함수는 티무르 담당
    def solve_mpc(self, ref):
        t0 = time.time()
        self.delta_prev_p.value = self.last_delta

        x_p = self.x + self.v * math.cos(self.yaw) * self.DT
        y_p = self.y + self.v * math.sin(self.yaw) * self.DT
        v_p = self.v + self.last_a * self.DT
        yaw_p = self.yaw + self.v / self.L * math.tan(self.last_delta) * self.DT

        self.x0_p.value = np.array([x_p, y_p, v_p, yaw_p])
        self.ref_p.value = ref

        for k in range(self.N):
            A, B, C = self.get_linear_model(max(self.v, 0.5), ref[3, k])
            self.A_p[k].value = A
            self.B_p[k].value = B
            self.C_p[k].value = C
        
        if self.avoiding:
            prob = self.prob_avoid
        else:
            prob = self.prob

        prob.solve(solver=cp.OSQP, warm_start=True)
        self.get_logger().info(f"solve {(time.time() - t0) * 1000:.0f} ms")

        if prob.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            self.last_delta = self.u.value[1, 0]
            self.last_a = self.u.value[0, 0]
            return self.u.value[0, 0], self.u.value[1, 0]
        else:
            self.get_logger().warn(f"MPC failed: {prob.status}")
            return 0.0, self.last_delta

    # control_loop 함수는 티무르 담당
    def control_loop(self):
        if self.x is None or self.v is None or not self.wpnts:
            return
        else:
            ref = self.get_reference()
            a, delta = self.solve_mpc(ref)         

            msg = AckermannDriveStamped()
            speed = self.v + a * self.DT
            speed = np.clip(speed, 0.0, self.max_speed)
            msg.drive.steering_angle = float(delta)
            msg.drive.speed = float(speed)
            self.get_logger().info(f"v={self.v:.2f} a={a:.2f} delta={delta:.3f} speed={speed:.2f}")
            self.drive_pub.publish(msg)


def main():
    rclpy.init()

    node = MPCNode()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__=='__main__':
    main()
