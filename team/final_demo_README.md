# EL 프로젝트 최종 데모 — 팀 레이스 스택 (`team_stack`)

> 이 파일은 `/home/misys/README.md` 로 쓰기 위한 초안입니다.
> `<< >>` 로 표시한 부분은 팀이 직접 채워야 합니다. 시뮬레이터와 race manager 실행 명령은 수업에서 배포한 명령으로 바꿔 주세요.

---

## [레이스 스택 사용법]

조교님은 아래 명령을 **위에서부터 순서대로, 터미널 창 3개에** 복사해 붙여넣기만 하면 됩니다.
명령은 모두 `misys:final_demo` 컨테이너 안에서 실행합니다.

### 터미널 1 — 시뮬레이터 + RViz (베를린 맵)

```bash
source /opt/ros/humble/setup.bash
source ~/forza_ws/race_stack/install/setup.bash
<< 수업에서 배포한 시뮬레이터 실행 명령. 예: ros2 launch stack_master base_system_launch.xml sim:=true map_name:=berlin racecar_version:=SIM >>
```

### 터미널 2 — 팀 레이스 스택 (위치 추정 → 장애물 인식 → 플래너 → MPC)

```bash
source /opt/ros/humble/setup.bash
source ~/forza_ws/race_stack/install/setup.bash
ros2 launch team_stack team_stack_launch.py map_dir:=$HOME/forza_ws/race_stack/stack_master/maps/berlin rviz:=true
```

- 실행하면 차는 **위치 추정이 수렴할 때까지 정지**해 있습니다(보통 1초 이내). 그 뒤 스스로 출발합니다.
- `rviz:=true` 로 팀 RViz 창(파티클, 추정 위치, 계획 경로, 인식된 장애물)이 함께 뜹니다.
- 수업 스택의 `time_trials_launch.xml` / `head_to_head_launch.xml` 은 **실행하지 않습니다** (그쪽 제어기도 `/drive` 를 내보내기 때문).

### 터미널 3 — Race manager

```bash
source /opt/ros/humble/setup.bash
source ~/forza_ws/race_stack/install/setup.bash
<< 수업에서 배포한 race manager 실행 명령 (장애물 1 / 3 / 5개) >>
```

### 종료
각 터미널에서 `Ctrl + C`.

---

## [변경 사항들]

강사 배포 이미지 `misys:forza_full` 과 비교해 **추가만** 했고, 기존 파일은 수정하지 않았습니다
(F1Tenth Gym 시뮬레이터, race manager 내부 코드 수정 없음).

| 구분 | 경로 | 내용 |
|---|---|---|
| 추가 | `~/forza_ws/race_stack/team_stack/` | 팀 레이스 스택 ROS2 패키지 전체 (아래 구조) |
| 추가 | `~/README.md` | 이 문서 |
| 추가 | `~/install_final_demo.sh` | 위 패키지 설치·빌드 스크립트 |
| 추가 | `~/git_commit_history.txt` | `git log --stat` 출력 |
| 추가 | `~/final_demo.mp4` | 자체 평가 영상 |

`install_final_demo.sh` 는 `team_stack/` 을 `~/forza_ws/race_stack/` 아래에 복사하고, 파이썬 의존성(numpy, scipy, numba, quadprog, Pillow, PyYAML; 모두 `forza_full` 에 이미 있음)을 확인한 뒤 `colcon build --packages-select team_stack` 을 실행합니다.

---

## [내부 조사가 요구되는 파일들]

`git log --stat --author="<이름>"` 결과를 보고 담당자를 채워 주세요.
한 파일 안에서 함수마다 담당자가 다르면 각 함수 위에 `# <함수명> 함수는 <이름> 담당` 주석을 답니다.

| 파일 | 내용 | 담당 |
|---|---|---|
| `team_stack/team_stack/localization/pf.py` | 파티클 필터(MCL): 트랙 기반 전역 초기화, 슬립 반영 모션 모델, 빔 센서 모델, 가려진 빔 제거 | << >> |
| `team_stack/team_stack/common/occupancy.py` | 맵 로딩, 거리장, numba 레이 마칭 | << >> |
| `team_stack/team_stack/perception/detector.py` | 맵에 없는 LiDAR 점 추출, Adaptive Breakpoint 군집화, Frenet 추적 | << >> |
| `team_stack/team_stack/planning/adam3_planner.py` | ADAM III 플래너: 주행 모드 판단, 장애물 계층, 동적 경유점, 베지어 후보 생성·선택, 연속 장애물 그룹 처리 | << >> |
| `team_stack/team_stack/planning/local_planner.py` | 궤적 QP: 통로·곡률·가속도 제약, 여유 단계 완화, 속도 프로파일 | << >> |
| `team_stack/team_stack/control/mpc.py` | LTV-MPC: 슬립·언더스티어 보상, 지연 보상, 적분 동작, 속도 명령 | << >> |
| `team_stack/team_stack/common/track.py`, `common/qp.py` | 레이싱라인/Frenet 변환, QP 솔버 | << >> |
| `team_stack/team_stack/nodes/*.py` | ROS2 노드 4개 | << >> |
| `team_stack/launch/`, `team_stack/config/` | 런치 파일, 파라미터, RViz 설정 | << >> |
| `team_stack/tools/offline_sim.py` | ROS 없이 gym으로 전체 스택을 반복 시험하는 도구 | << >> |
| `install_final_demo.sh`, `README.md` | 설치 스크립트, 문서 | << >> |

최종 코드에 포함되지 않은 시도가 있으면 여기에 "(최종 코드 미포함)" 으로 표시해 추가합니다.

---

## [자체 평가 결과]

`final_demo.mp4` 기준 (best lap time 은 highest lap count 안에서 얻은 값).

| 항목 | 값 |
|---|---|
| obs1_best_lap_time | << >> s |
| obs1_highest_lap_count | << >> |
| obs3_best_lap_time | << >> s |
| obs3_highest_lap_count | << >> |
| obs5_best_lap_time | << >> s |
| obs5_highest_lap_count | << >> |

---

## 스택 구조 (요약)

```
/scan ─────────────┬──────────────────────────────┐
/state_estimation/odom (twist만 사용)              │
   │               │                              │
   ▼               ▼                              ▼
team_pf  ──/team/pf/odom──▶ team_perception ──/team/obstacles──▶ team_planner ──/team/local_path──▶ team_control ──/drive──▶ 시뮬레이터
(파티클 필터)                (장애물 인식·추적)                   (ADAM III 플래너)                       (LTV-MPC)
```

- **Ground Truth 미사용**: 시뮬레이터 odom의 pose와 TF는 쓰지 않습니다. 위치는 LiDAR + 속도(twist)만으로 추정하고, 출발 위치도 레이싱라인을 따라 파티클을 뿌려 스스로 찾습니다.
- **플래너 1개 + 제어기 1개**: 장애물이 없으면 같은 QP의 해가 레이싱라인(d = 0)이 됩니다. MUX나 상태 머신이 없습니다.
- **구간별 하드코딩 없음**: 좌표·웨이포인트 인덱스 상수가 없고, 모든 파라미터는 레이스 전체에 공통입니다.
