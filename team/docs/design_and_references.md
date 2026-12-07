# team_stack 설계 메모와 참고 문헌

## 1. 노드 구성

| 노드 | 소스 | 입력 | 출력 | 한 줄 설명 |
|---|---|---|---|---|
| `team_pf` | `nodes/pf_node.py`, `localization/pf.py`, `common/occupancy.py` | `/scan`, `/state_estimation/odom`(twist만), `/initialpose` | `/team/pf/odom`, `/team/pf/particles` | 파티클 필터(MCL)로 맵 위 자차 위치를 추정 |
| `team_perception` | `nodes/perception_node.py`, `perception/detector.py` | `/scan`, `/team/pf/odom` | `/team/obstacles`, `/team/obstacles/markers` | 맵에 없는 LiDAR 점을 묶어 장애물로 인식하고 Frenet 좌표로 추적 |
| `team_planner` | `nodes/planner_node.py`, `planning/adam3_planner.py`, `planning/local_planner.py` | `/team/pf/odom`, `/team/obstacles` | `/team/local_path`, `/team/local_path/markers` | 레이싱라인 추종과 회피를 하나의 QP로 계획, 속도 프로파일 생성 |
| `team_control` | `nodes/control_node.py`, `control/mpc.py` | `/team/pf/odom`, `/team/local_path` | `/drive` | LTV-MPC로 조향, 속도 프로파일로 속도 명령 |

## 2. 핵심 알고리즘과 수정 사항

### 위치 추정 — 파티클 필터 (`localization/pf.py`)
- 원리: 속도(odom twist)로 파티클을 이동하고, 각 파티클 위치에서 맵에 레이캐스팅한 기대 거리와 실제 LiDAR 거리를 비교해 가중치를 매긴 뒤 리샘플링합니다.
- 수정·추가한 점:
  - **GT 없이 시작**: 레이싱라인을 따라 6000개 파티클을 뿌려 전역 위치 추정 → 수렴 후 1200개로 줄임.
  - **슬립 모델**: 시뮬레이터 odom에 횡속도가 없어서, 정상상태 단일 트랙 모델로 `v_y = (l_r − v²/(μ g C_r))·ω` 를 추정해 모션 모델에 넣음.
  - **가려진 빔 제거**: 현재 추정 위치에서 맵이 예측한 거리보다 0.35 m 이상 짧은 빔(장애물에 맞은 빔)은 가중치 계산에서 제외.
  - 레이캐스팅은 거리장 위 레이 마칭을 numba로 JIT 컴파일.

### 장애물 인식 (`perception/detector.py`)
- 맵 벽에서 0.22 m 이상 떨어져 있고 트랙 안에 있는 점만 후보로 남기고, Adaptive Breakpoint Detector로 연속된 빔을 군집화합니다.
- 추적: 장애물은 정적이므로 보인 범위로 즉시 커지고 현재 보이는 범위로 천천히 줄어듭니다. LiDAR는 앞면만 보므로 안 보이는 깊이는 보이는 폭 이상이라고 가정합니다. 가려져 있으면 유지하고, 그 자리를 레이저가 통과할 때만 지웁니다.

### 플래너 — ADAM III 경유점 + QP 궤적 (`planning/adam3_planner.py` + `planning/local_planner.py`)
ADAM III(최희재·송봉섭, 2014)를 레이스 트랙 Frenet 좌표계에 맞춰 구현했습니다.

| 논문 | 구현 |
|---|---|
| 3.1 주행 모드 판단: 경로와 장애물 거리 ≤ δ (식 1), TTC = R/v ≤ β (식 2) | 같음. 이전 경로 기준, β = 1.6 s |
| 정적 경유점 | 레이싱라인. SW = 마지막 장애물 뒤 레이싱라인 위 점 (거리 3가지 후보) |
| 3.2 거리별 계층 (식 3) | 같음 (γ = 2 m, 최대 4계층) |
| 동적 경유점: 장애물 사이 중앙 (식 4), 바깥 장애물 옆 접점 (식 5) | 같음. 경유점은 장애물 옆을 따라가는 진입·이탈 두 점으로 두고, 그 구간 전체의 트랙 경계로 검사 |
| 3.3 cubic Bezier 후보 (식 6~9) | 같음. 계층마다 경유점 하나씩 고른 모든 조합 × 핸들 길이 ε 3가지 |
| 장애물과 δ 이내 후보 제거 (식 1) | 같음 + 트랙 경계, 조향 가능 곡률 검사 |
| 3.4 이전 궤적과 진행방향 차이 ≥ ζ 이면 제거 (식 10) | 같음 (η = 1 m, ζ = 0.35 rad) |
| 최대 횡방향 변화량 최소 후보 선택 (식 11) | 같음 |

- **연속 장애물**: 위험 장애물이 하나라도 있으면, 레이싱라인 복귀 지점 전에 있는 뒤쪽 장애물까지 한 그룹으로 묶어 계층·경유점·후보를 한꺼번에 만듭니다. 앞 장애물만 보고 경로를 만들었다가 뒤 장애물 때문에 급히 바꾸는 일을 막습니다. 인식 거리도 8 m → 10 m로 늘렸습니다.
- **넓은 쪽 우선 (논문에 추가)**: 기본은 논문 식 11대로 레이싱라인에서 덜 벗어나는 쪽을 고릅니다. 다만 그쪽 장애물–벽 사이 빈 폭이 `narrow_width`(1.0 m)보다 좁고 반대쪽이 더 넓으면, 좁은 정도에 비례한 비용(`gap_weight`)을 더해 넓은 쪽으로 돌아갑니다.
- **궤적 생성 (논문과 다른 점)**: 선택된 베지어 후보로 각 장애물의 통과 방향만 정하고, 실제 궤적은 아래 QP로 그 방향을 지키며 부드럽게 만듭니다. 장애물에 가까워진 뒤에는 통과 방향을 바꾸지 않습니다.
- 오프라인 비교 (속도 배율 0.8, 장애물 1·3·5개 × 시드 6개 = 18회, 100 s): 논문 그대로(베지어 궤적) 충돌 11/18, QP 단독 4/18, **ADAM III + QP 2/18** → 기본값으로 사용. `adam3_trajectory: bezier` 로 논문 그대로의 베지어 궤적도 쓸 수 있습니다.

### 궤적 QP (`planning/local_planner.py`)
- 레이싱라인 기준 횡오프셋 d(s)를 QP로 최적화합니다: 레이싱라인 유지 + 부드러움 비용, 트랙/장애물 통로 제약, 곡률(조향 한계) 제약, 그 지점에서 예상되는 속도로 가능한 회피 횡가속도 제약. QP는 quadprog(Goldfarb–Idnani)로 풉니다.
- 통과 방향: 장애물마다 왼쪽/오른쪽 빈 폭을 비교해 넓은 쪽을 고르고(둘 다 넓으면 레이싱라인에 가까운 쪽), 한 번 정하면 유지합니다. 장애물이 조금 더 크다고 가정하고 판단하며, 장애물에 가까워진 뒤에는 방향을 바꾸지 않습니다(늦은 방향 전환이 시험에서 가장 흔한 충돌 원인이었음).
- QP가 불가능하면 회피 가속도 제약 해제 → 여유 축소 순으로 단계적으로 완화하고, 단계마다 속도 상한을 낮춥니다. 그래도 안 되면 저속으로 진행합니다.
- 계획은 이전 계획에서 이어 시작하고(d_0 고정, d_1은 헤딩 소프트 제약), 곡률 제약은 첫 샘플부터 적용해 계획 앞부분에 급격한 꺾임이 생기지 않게 합니다.
- 장애물이 없으면 해가 d = 0, 즉 레이싱라인 그대로입니다 → 플래너 1개, MUX 없음.

### 제어 — LTV-MPC (`control/mpc.py`)
- 경로 오차 상태 [e_y, e_ψ, δ] 의 선형 시변 모델을 20스텝(0.8 s)으로 응축해 조향 시퀀스에 대한 박스 제약 QP를 풉니다.
- 수정·추가한 점: 언더스티어 계수 반영, 요레이트로 추정한 슬립각 반영, 지연 보상(0.03 s), 남는 정상상태 오차용 누설 적분, 속도 루프 지연을 보완하는 가속 리드, 속도에 따른 조향 상한(고속에서 풀 조향으로 스핀하는 것 방지), 마찰원 제한(코너에서 측가속도가 클 때 급제동·급가속을 줄여 오버스티어 방지).
- `mpc.model: dynamic` 으로 바꾸면 선형 단일 트랙(동역학) 모델로 예측합니다. 오프라인 시험에서는 기구학 모델 + 슬립 보상과 추종 오차가 비슷해서 기본값은 `kinematic` 입니다.

### 시뮬레이터 충돌 판정에 대해 알아둘 점
f1tenth_gym(2025 버전)은 LiDAR 빔마다 iTTC로 충돌을 판정하는데, 이때 차체 상자를 **LiDAR 위치(무게중심 앞 0.27 m) 기준**으로 잡습니다. 실제 판정 상자의 앞끝이 무게중심 앞 약 0.43 m에 있다는 뜻이라, 벽에 비스듬히 다가갈 때 생각보다 일찍 충돌로 처리됩니다. 그래서 벽 여유(`wall_margin`)를 0.22 m로 잡았습니다.

## 3. 외부에서 가져온 것 / 직접 만든 것
- 직접 작성: 위 네 모듈 전부. 외부 코드 이식은 없습니다.
- 사용한 외부 라이브러리: numpy, scipy, numba, quadprog(Goldfarb–Idnani QP, race_stack 이미지에 포함).
- 오프라인 시험: `tools/offline_sim.py` 가 f1tenth_gym에서 ROS 없이 전체 스택을 돌립니다. 장애물을 랜덤으로 맵에 그려 넣고, 랩타임·충돌을 시뮬레이터 pose로 측정합니다. 스택 자체는 그 pose를 읽지 않습니다.

## 4. 참고 문헌

| # | 문헌 | 어디에 썼나 |
|---|---|---|
| 1 | S. Thrun, W. Burgard, D. Fox, *Probabilistic Robotics*, MIT Press, 2005 | 파티클 필터, 빔 센서 모델, low-variance 리샘플링 |
| 2 | C. Walsh, S. Karaman, "CDDT: Fast Approximate 2D Ray Casting for Accelerated Localization", ICRA 2018 (range_libc) | 거리장 레이 마칭, 센서 모델 squash 계수 |
| 3 | D. Fox, "KLD-Sampling: Adaptive Particle Filters", NIPS 2001 | 초기화 후 파티클 수를 줄이는 아이디어 |
| 4 | G. A. Borges, M.-J. Aldon, "Line Extraction in 2D Range Images for Mobile Robotics", J. Intelligent and Robotic Systems 40, 2004 | Adaptive Breakpoint Detector 군집화 |
| 5 | N. Baumann et al., "ForzaETH Race Stack — Scaled Autonomous Head-to-Head Racing on Fully Commercial off-the-Shelf Hardware", J. Field Robotics, 2024 (arXiv:2403.11784) | 전체 구조, 맵 기반 장애물 검출, Frenet 회피 |
| 6 | M. Werling, J. Ziegler, S. Kammel, S. Thrun, "Optimal Trajectory Generation for Dynamic Street Scenarios in a Frenét Frame", ICRA 2010 | Frenet 좌표계 계획 |
| 7 | A. Heilmeier et al., "Minimum Curvature Trajectory Planning and Control for an Autonomous Race Car", Vehicle System Dynamics 58(10), 2020 | 레이싱라인(global_waypoints.json), 횡오프셋 QP와 곡률 선형화 |
| 0 | 최희재, 송봉섭, "정적 장애물 회피를 위한 경로 계획: ADAM III", 한국자동차공학회논문집 22(3), pp.241-249, 2014. doi:10.7467/KSAE.2014.22.3.241 | 플래너: 주행 모드 판단, 계층, 동적 경유점, 베지어 후보, 후보 제거·선택 |
| 8 | P. Bender, Ö. Ş. Taş, J. Ziegler, C. Stiller, "The Combinatorial Aspect of Motion Planning: Maneuver Variants in Structured Environments", IEEE IV 2015 | 통과 방향 조합별로 볼록 문제를 풀어 고르는 방식 |
| 9 | J. Kong, M. Pfeiffer, G. Schildbach, F. Borrelli, "Kinematic and Dynamic Vehicle Models for Autonomous Driving Control Design", IEEE IV 2015 | MPC용 차량 모델 |
| 10 | R. Rajamani, *Vehicle Dynamics and Control*, 2nd ed., Springer, 2012 | 경로 오차 동역학, 언더스티어 계수, 정상상태 슬립각 |
| 11 | F. Borrelli, A. Bemporad, M. Morari, *Predictive Control for Linear and Hybrid Systems*, Cambridge Univ. Press, 2017 | 응축형 LTV-MPC |
| 12 | D. Goldfarb, A. Idnani, "A Numerically Stable Dual Method for Solving Strictly Convex Quadratic Programs", Mathematical Programming 27, 1983 | 플래너 QP 풀이(quadprog) |
| 13 | M. Hintermüller, K. Ito, K. Kunisch, "The Primal-Dual Active Set Strategy as a Semismooth Newton Method", SIAM J. Optim. 13(3), 2002 | MPC 박스 제약 QP 풀이 |
| 14 | M. O'Kelly, H. Zheng, D. Karthik, R. Mangharam, "F1TENTH: An Open-source Evaluation Environment for Continuous Control and Reinforcement Learning", PMLR 123, 2020 | 오프라인 시험용 시뮬레이터 |

GitHub: ForzaETH race_stack — https://github.com/ForzaETH/race_stack , range_libc — https://github.com/kctess5/range_libc , quadprog — https://github.com/quadprog/quadprog
