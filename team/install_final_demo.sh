#!/bin/bash
# install_final_demo.sh
# misys:forza_full 컨테이너 안에서 실행하면 팀 레이스 스택(team_stack)을 설치하고 빌드한다.
#   bash install_final_demo.sh
# 이 스크립트와 같은 폴더에 team_stack/ 폴더가 있어야 한다.
set -e

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="${RACE_STACK_WS:-$HOME/forza_ws/race_stack}"   # colcon 워크스페이스 (race_stack)
PKG_SRC="$SRC_DIR/team_stack"

echo "[1/4] 확인: 워크스페이스 $WS"
if [ ! -d "$WS" ]; then
  echo "  !! $WS 가 없습니다. RACE_STACK_WS=<경로> bash install_final_demo.sh 로 지정하세요."
  exit 1
fi
if [ ! -f "$PKG_SRC/package.xml" ]; then
  echo "  !! $PKG_SRC/package.xml 이 없습니다. zip을 푼 폴더에서 실행하세요."
  exit 1
fi

echo "[2/4] 패키지 복사 -> $WS/team_stack"
if [ "$(readlink -f "$PKG_SRC")" != "$(readlink -f "$WS/team_stack")" ]; then
  rm -rf "$WS/team_stack"
  cp -r "$PKG_SRC" "$WS/team_stack"
fi

echo "[3/4] 파이썬 의존성 확인 (numpy, scipy, numba, quadprog, Pillow, PyYAML)"
python3 - <<'PY' || pip3 install --user "quadprog~=0.1.11" numba scipy Pillow pyyaml
import numpy, scipy, numba, quadprog, PIL, yaml
print("  python deps ok")
PY

echo "[4/4] colcon build (team_stack)"
set +u
source /opt/ros/humble/setup.bash
if [ -f "$WS/install/setup.bash" ]; then
  source "$WS/install/setup.bash"     # f110_msgs, ackermann_msgs 등
fi
cd "$WS"
colcon build --packages-select team_stack --symlink-install
echo
echo "설치 완료. 실행 방법은 ~/README.md 의 [레이스 스택 사용법] 을 따르세요."
