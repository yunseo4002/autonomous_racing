#!/usr/bin/env bash
set -euo pipefail

# Place this script in race_stack/ or race_stack/particle_filter/.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "$SCRIPT_DIR/particle_filter/range_libc/pywrapper" ]]; then
    WS="$SCRIPT_DIR"
elif [[ -d "$SCRIPT_DIR/range_libc/pywrapper" ]]; then
    WS="$(dirname "$SCRIPT_DIR")"
else
    WS="${HOME}/forza_ws/race_stack"
fi
WRAPPER="$WS/particle_filter/range_libc/pywrapper"
ROS_SETUP=/opt/ros/humble/setup.bash

trap 'printf "\n설치 실패 (line %s). 위 오류를 확인하세요.\n" "$LINENO" >&2' ERR
[[ -f "$WRAPPER/setup.py" ]] || { echo "setup.py를 찾을 수 없습니다: $WRAPPER" >&2; exit 1; }
[[ -f "$ROS_SETUP" ]] || { echo "ROS2 Humble 환경을 찾을 수 없습니다." >&2; exit 1; }
command -v python3 >/dev/null
command -v colcon >/dev/null

# ROS setup scripts may refer to unset environment variables.
set +u
source "$ROS_SETUP"
set -u

printf '\n[1/3] RangeLib 재빌드 및 설치\n'
cd "$WRAPPER"
python3 setup.py build_ext --force
if [[ $(id -u) -eq 0 ]]; then
    python3 setup.py install
else
    sudo python3 setup.py install
fi

printf '\n[2/3] Particle Filter 패키지 빌드\n'
cd "$WS"
colcon build --packages-select particle_filter
set +u
source install/setup.bash
set -u

printf '\n[3/3] RangeLib 및 ROS2 패키지 확인\n'
python3 - <<'PY'
import range_libc
print('RangeLib:', range_libc.__file__)
name = 'calc_range_repeat_angles_eval_log_sensor_model'
if not hasattr(range_libc.PyCDDTCast, name):
    raise SystemExit(f'ERROR: PyCDDTCast.{name} is missing')
print('Log Weight API: True')
PY
ros2 pkg prefix particle_filter
printf '\n설치 완료. 현재 터미널에서 다음 명령을 실행하세요:\n'
printf 'source /opt/ros/humble/setup.bash\n'
printf 'source %q\n' "$WS/install/setup.bash"
