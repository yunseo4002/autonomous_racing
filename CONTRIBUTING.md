# 팀 작업 규칙 (EL 프로젝트 최종 평가)

> 기여도는 **git 커밋 기록**과 **README.md**로 평가됩니다.
> 1장은 교수님 공지 규칙(필수), 2장부터는 사고 방지를 위한 팀 규칙입니다.

**주요 일정**
- 제출 마감: **12월 14일(월) 23:59** — 문화관 408호 팀 지정 PC에 `misys:final_demo` 이미지 설치
- 평가 당일: **12월 16일(수)** 10:00–20:00 — **전원 참석 필수** (불참자는 프로젝트 0점)

---

## 1. 교수님 공지 규칙 (필수)

### 1-1. 커밋

| # | 규칙 | 지키지 않으면 |
|---|------|---------------|
| 1 | 각 팀원은 **본인의 git 계정(이름/이메일)으로 직접 커밋** | 본인 기여도 인정 안 됨 |
| 2 | "[내부 조사가 요구되는 파일들]"이 속한 폴더는 모두 **`.git` 디렉토리 포함** (제출 도커 이미지 안에도) | 기여도 평가 불가 |
| 3 | **마감 직전 1명이 전체 코드를 한꺼번에 커밋(단일 커밋) 금지** | 기여도 측면 감점 |
| 4 | **공백 수정 / 줄바꿈 / 주석 추가만 있는 커밋은 기여도에서 제외** — 핵심 로직 구현·디버깅 중심으로 AI + 강사가 평가 | 커밋해도 0으로 취급 |
| 5 | `git log --stat` 결과를 **`git_commit_history.txt`** 로 제출 | 제출물 누락 |

- **함수별 담당자 표시**: 한 파일 안에서 함수마다 담당자가 다르면, 각 함수 위에 함수 이름과 담당자 이름을 나란히 주석으로 적기
  ```python
  # compute_lookahead 함수는 홍길동 담당
  def compute_lookahead(...):
  ```
- **README "[내부 조사가 요구되는 파일들]"**: 각자 `git log --stat --author="본인이름"`으로 본인이 수정한 파일 목록을 확인해서 옮겨 적기
- 리더 역할 · 코드 통합 역할을 할수록 정성 평가에서 가점

### 1-2. 코드 (위반 시 감점 또는 0점)

| 규칙 | 결과 |
|------|------|
| **F1Tenth Gym 시뮬레이터 · race manager 내부 코드 수정 금지** — 제공된 패키지 그대로 사용 | 중요 규칙 위반 |
| **주행 중 Ground Truth 사용 금지** (장애물 위치·크기, 자차 포즈 등. 학습 때는 사용 가능, Berlin 지도 자체는 GT 아님) | 감점 |
| **구간별 하드코딩 금지** — 특정 좌표 구간마다 lookahead 변경, 웨이포인트 인덱스나 (x, y) 좌표를 상수로 박기 등 | **대폭 감점** |
| 논리적 근거 없이 여러 플래너·제어기·신경망을 **MUX 구조**로 쓰기 | 감점 |
| `install_final_demo.sh`가 없거나 동작하지 않음 | **프로젝트 0점** |
| README "[레이스 스택 사용법]" 절차대로 실행이 안 됨 | **프로젝트 0점** |
| 타 팀 PC 접근 · 파일 훼손 | 절대 금지 |

> 참고: 정량 평가에서는 IMU/Odometry 등 센서 토픽에 **노이즈가 들어갑니다**(크기 비공개). 노이즈 없는 환경에서만 잘 달리는 코드는 위험합니다.

---

## 2. 저장소 구조와 시작하기

### 2-1. baseline = 배포된 원본
- 저장소의 **첫 race_stack 커밋은 강사 배포 이미지 `misys:forza_full`의 원본 그대로**이며, `baseline` 태그가 달려 있습니다.
- **팀의 작업(기여도)은 `baseline` 이후 커밋**입니다. baseline 커밋은 누구의 기여도도 아닙니다. (README·발표 자료에도 이 사실을 명시)
- ⚠️ **`baseline` 태그는 절대 삭제하거나 옮기지 마세요.** "[변경 사항들]"과 설치 스크립트가 전부 이 태그를 기준으로 만들어집니다.

```bash
git checkout baseline   # 원본 상태 보기 (다 보고 나면 git checkout main)
```

### 2-2. 처음 한 번만: git 계정 설정

자기 PC(또는 자기가 쓰는 컨테이너)에서 실행하세요. 이메일은 **GitHub 계정 이메일**과 맞추면 GitHub에서도 작성자가 제대로 표시됩니다.

```bash
git config --global user.name "본인이름"
git config --global user.email "github계정이메일"

# 확인
git config --global user.name
git config --global user.email
```

### 2-3. 처음 한 번만: 내 컨테이너에 저장소 받기
`misys:forza_full` 컨테이너 안의 **기존 race_stack 폴더를 저장소로 교체**합니다.

```bash
cd ~/forza_ws
mv race_stack race_stack_orig          # 기존 원본은 백업
git clone https://github.com/yunseo4002/autonomous_racing.git race_stack
# 이후 평소처럼 워크스페이스에서 colcon build
```

> push할 때 비밀번호 대신 **GitHub Personal Access Token**을 입력합니다.
> (GitHub → Settings → Developer settings → Personal access tokens)

---

### 2-4. 제출용 README 작성 위치
- 제출용 README는 저장소의 **`submission/README.md`** 를 다 같이 편집합니다. (제출 시 `/home/misys/README.md` 로 복사)
- **"[내부 조사가 요구되는 파일들]"은 본인 이름 아래만** 수정 → 동시에 고쳐도 충돌이 거의 없음
- 파일을 추가·수정하는 PR 안에서 README도 **같이** 업데이트 (마감 때 몰아서 쓰지 않기)
- 한글이 들어간 긴 내용은 터미널에 붙여넣지 말고 GitHub 웹이나 VS Code 같은 편집기로 수정 (글자 깨짐)

## 3. 커밋 컨벤션

### 자주, 작게, 의미 있게
- 기능 하나 / 버그 하나 고칠 때마다 커밋
- 며칠치 작업을 한 커밋에 몰지 않기
- 포맷팅·주석 정리는 로직 변경과 **따로** 커밋 (로직 커밋이 묻히지 않게)

### 커밋 메시지 형식
```
[태그] 무엇을 했는지 한 줄 요약

(선택) 왜 했는지, 어떤 결과가 나왔는지
```

| 태그 | 용도 | 예시 |
|------|------|------|
| `feat` | 새 기능 / 알고리즘 | `[feat] 장애물 회피용 spline planner 추가` |
| `fix` | 버그 수정 | `[fix] 장애물 5개일 때 경로 생성 실패 수정` |
| `tune` | 파라미터 튜닝 | `[tune] 속도 프로파일 최대 가속도 조정` |
| `refactor` | 동작은 같고 구조만 변경 | `[refactor] perception 노드 함수 분리` |
| `docs` | README 등 문서 | `[docs] 레이스 스택 사용법 작성` |
| `chore` | 설치 스크립트, 설정 등 | `[chore] install_final_demo.sh 작성` |

---

## 4. 브랜치 · PR 규칙

### 브랜치
- **main에 직접 push 하지 않기** — 각자 브랜치에서 작업 후 PR
- 브랜치 이름: `태그/내용` (예: `feat/obstacle-planner`, `fix/lap-crash`)

```bash
git checkout main
git pull
git checkout -b feat/obstacle-planner
# ... 작업 & 커밋 ...
git push -u origin feat/obstacle-planner   # 이후 GitHub에서 PR 생성
```

### PR
- **기능 하나 = PR 하나**, 작게
- PR 설명에 적을 것:
  - 무엇을 / 왜 바꿨는지
  - 테스트 결과 (장애물 1·3·5개 lap time, lap count, 충돌 여부)
- 머지 전 확인:
  - [ ] `colcon build` 통과
  - [ ] 시뮬레이터에서 최소 1바퀴 완주
  - [ ] 다른 팀원 1명 이상 확인 (Approve)
  - [ ] 1-2의 코드 규칙 위반 없음 (GT 사용, 하드코딩 등)

### ⚠️ Squash merge 금지
Squash merge를 하면 PR 안의 커밋들이 **하나로 뭉개져서 개인 커밋 기록이 사라집니다.**
머지는 **"Create a merge commit"** 또는 **"Rebase and merge"** 만 사용하세요.
(Settings → General → Pull Requests에서 "Allow squash merging" 체크 해제)

---

## 5. 사고 방지 규칙

### 5-1. Git 사고
- **`git push --force` / `git push -f` 금지** — 다른 사람 커밋이 통째로 날아갑니다
- **`git reset --hard`, `git clean -fd` 실행 전에는 한 번 더 확인** — 커밋 안 한 작업이 복구 불가로 사라집니다
- push 전에는 항상 `git pull --rebase`로 최신 코드 반영
- 충돌(conflict)이 나면 **상대방 코드를 지우기 전에 작성자에게 먼저 물어보기**
- **공용 PC·공용 컨테이너에서는 커밋 전에 `git config user.name` 확인** — 다른 사람 이름으로 커밋되면 기여도가 엉뚱한 사람에게 갑니다
- GitHub 토큰·비밀번호를 코드나 커밋에 넣지 않기
- 실습실 PC에서 GitHub에 로그인했다면 **작업 후 로그아웃 / 저장된 인증 정보 삭제**

### 5-2. 올리면 안 되는 파일
- `build/`, `install/`, `log/` (colcon 빌드 결과물), rosbag (`*.bag`, `*.db3`) → 저장소 `.gitignore`에 **이미 등록됨**
- **100MB 넘는 파일** (GitHub에서 거부) — 신경망 가중치·큰 맵 파일은 올리기 전 크기 확인
- `git add .` 후에는 `git status`로 엉뚱한 파일이 섞이지 않았는지 확인

### 5-2-1. 원본에서 건드리면 안 되는 부분 확인
시뮬레이터(F1Tenth Gym)와 race manager는 수정 금지입니다. 아래 명령 결과가 **비어 있어야** 합니다.
```bash
git diff baseline --stat -- base_system/f110_simulator/f1tenth_gym base_system/f110_simulator/f1tenth_gym_ros <race_manager 경로>
```

### 5-3. 잘 달리던 버전 잃어버리지 않기
- 결과가 좋게 나온 버전은 **바로 태그**를 달아 둡니다
  ```bash
  git tag -a best-obs5-v1 -m "obs5: 10 laps, best 12.34s"
  git push origin --tags
  ```
- 파라미터를 바꿀 때는 **이전 값과 결과를 커밋 메시지에** 남기기
- 평가 때는 run 사이에 알고리즘·파라미터 수정이 불가하므로, **장애물 1·3·5개를 하나의 설정으로** 모두 통과하는지 확인

### 5-4. 제출물 사고 (0점 방지)
- **"[변경 사항들]"과 설치 스크립트는 baseline과의 차이로 만들기** — 손으로 기억해서 적으면 빠뜨립니다
  ```bash
  git diff baseline --name-status   # A=추가, M=수정, D=삭제된 파일 목록
  ```
  → 이 목록에 있는 파일이 `install_final_demo.sh`에 **전부** 반영됐는지 확인
- **`install_final_demo.sh`는 마감 직전이 아니라 미리, 주기적으로 테스트**
  → 깨끗한 `misys:forza_full` 컨테이너를 새로 띄워서 스크립트만 실행 → 데모가 되는지 확인
- **README "[레이스 스택 사용법]"은 작성자가 아닌 다른 팀원이 그대로 따라 해서 검증**
  → 조교는 `source ./setup.bash` 같은 명령도 모른다고 가정. 복사·붙여넣기만으로 실행돼야 함
- 노이즈가 있어도 달리는지 확인 (센서 토픽에 노이즈 추가해서 테스트)
- 도커 이미지는 **백업본을 따로 저장** (`docker save`)
- 지정 PC 설치는 **마감 당일로 미루지 않기**

### 5-5. 팀 내부 일정 (권장)
| 날짜 | 할 일 |
|------|------|
| 12/11(금) | 기능 개발 마감 → 이후 버그 수정·튜닝만 |
| 12/12(토) | **코드 동결**, 최종 데모 영상 촬영, README·발표 자료 마무리 |
| 12/13(일) | 깨끗한 컨테이너에서 설치 스크립트 최종 검증, 이미지 백업 |
| 12/14(월) | 지정 PC에 이미지 설치 (늦어도 낮 시간에 완료) |

---

## 6. 제출 직전 체크리스트

- [ ] 모든 팀원 커밋이 각자 이름으로 찍혀 있는지 `git shortlog -sne`로 확인
- [ ] 함수별 담당자 주석 달았는지
- [ ] 1-2 코드 규칙 위반 없는지 (GT 사용, 구간별 하드코딩, 시뮬레이터·race manager 수정)
- [ ] `git diff baseline --stat -- <시뮬레이터·race manager 경로>` 결과가 비어 있는지
- [ ] `git diff baseline --name-status` 목록 = README "[변경 사항들]" = 설치 스크립트 반영 파일
- [ ] `baseline` 태그가 원본 커밋에 그대로 있는지 (`git show baseline --stat | head`)
- [ ] `git log --stat > git_commit_history.txt` 생성
- [ ] 도커 이미지(`misys:final_demo`) 안에 `.git` 포함됐는지
- [ ] `/home/misys` 아래 제출물: `README.md`, `install_final_demo.sh`, `git_commit_history.txt`, `final_demo.mp4`
- [ ] `cp submission/README.md /home/misys/` 로 복사했는지
- [ ] README 목차 4개: "[레이스 스택 사용법]", "[변경 사항들]", "[내부 조사가 요구되는 파일들]", "[자체 평가 결과]"
- [ ] 깨끗한 `misys:forza_full` 컨테이너에서 `install_final_demo.sh` → 데모 성공
- [ ] 다른 팀원이 README 절차만 보고 실행 성공
- [ ] 최종 발표 PDF (20매 이상, 슬라이드마다 발표자 이름 + 스크립트)
