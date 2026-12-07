"""
ADAM III 기반 정적 장애물 회피 경로 계획 (ROS 의존성 없는 순수 numpy 모듈)

참고 논문: 최희재·송봉섭, 「정적 장애물 회피를 위한 경로 계획: ADAM III」,
          한국자동차공학회논문집 22(3), 2014.

논문의 4단계 구조를 그대로 따르고, 좌표만 차량 X-Y 대신 레이스라인 기준
Frenet (s, d) 평면을 쓴다.

  1. 장애물 계층화 (식 3)        : 차량에서 가까운 순으로, 앞 장애물과 s 간격이 γ 이하이면 같은 계층.
                                  최대 3계층, 그 뒤 장애물은 충돌 검사에만 쓴다.
  2. 동적 경유점 생성 (식 4, 5)  : 같은 계층에서
                                  - 인접 장애물 사이 빈 공간이 충분하면 그 중앙 (식 4)
                                  - 계층 바깥쪽(장애물-벽 사이)은 장애물에서 (차폭/2 + 선호여유) 떨어진 점 (식 5).
                                    공간이 모자라면 남은 공간의 중앙으로 당긴다 [실용].
                                  - 레이스라인(d=0)이 비어 있으면 "그대로 지나가기" 경유점 [실용].
  3. 후보 경로 생성 (식 6~9)     : 차량 → 1계층 경유점 → (2·3계층 경유점) → 정적 경유점(레이스라인 복귀점)
                                  을 3차 베지어 곡선으로 잇는다. 첫 제어점은 차량 진행 방향 (식 6).
                                  제어점 거리 ε, 복귀 거리를 바꿔 후보를 늘린다 (식 8, 9 의 ε_r).
  4. 후보 삭제 (식 1, 10)        : 차량 외곽이 장애물·트랙 경계와 최소 여유 이하로 가까우면 삭제 (식 1 확장),
                                  η 앞 지점의 방향이 직전 경로와 ζ 이상 다르면 삭제 (식 10),
                                  조향 한계를 넘는 곡률이면 삭제 [실용].
     최종 선택 (식 11)           : 차량-정적 경유점 직선에서의 최대 횡편차가 가장 작은 후보.
                                  여기에 여유 거리·직전 경로 일관성 항을 더한다 [실용].

[실용] 표시는 논문에 없는, F1TENTH 좁은 트랙과 race_manager 배치(최소 통과폭 0.41 m)에
맞추려고 넣은 부분이다.

출력 경로는 전역 웨이포인트 인덱스에 맞춰 0.1 m 간격으로 만들고, MPC 가 쓰는
psi(방향각)·kappa(곡률)·속도까지 채운다.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np


# ----------------------------------------------------------------------------
# 파라미터 (논문 기호는 주석에)
# ----------------------------------------------------------------------------
@dataclass
class AdamParams:
    # --- 고려 범위 ---
    horizon: float = 8.0          # 앞으로 고려할 장애물 거리 [m]
    behind: float = 1.0           # 이미 옆/뒤에 있어도 충돌 검사에 넣을 거리 [m]

    # --- 식 (3) 계층화 ---
    gamma: float = 1.0            # γ: 같은 계층으로 묶는 s 간격 [m]
    max_layers: int = 3

    # --- 차량 외곽 (gym: width 0.2032, 라이다 0.27 m 앞 + 앞쪽 0.165 m) ---
    car_half_w: float = 0.11      # 차폭/2 [m]
    car_front: float = 0.45       # 기준점 → 앞 범퍼 [m]
    car_rear: float = 0.12        # 기준점 → 뒤 [m]

    # --- 식 (1), (5) 여유 ---
    c_pref: float = 0.14          # 장애물 옆을 지날 때 선호 여유 (차 옆면 ↔ 장애물) [m]  (식 5 의 1.5α 대응)
    c_min: float = 0.035          # 삭제 기준 최소 여유 (식 1 의 δ 대응) [m]
    c_wall: float = 0.05          # 트랙 경계와 최소 여유 [m]
    obs_min_half: float = 0.15    # 장애물 반폭 하한 (30 cm 큐브) [m]
    obs_max_half: float = 0.24    # 장애물 반폭 상한 (45° 회전 시 0.212) [m]
    obs_inflate: float = 0.02     # 인지 오차 보정 [m]

    # --- 식 (6)~(9) 후보 곡선 ---
    eps_list: Tuple[float, ...] = (0.4,)          # ε: 베지어 제어점 거리 비율 (논문 ε = 0.5, 계산량 때문에 하나만)
    return_lens: Tuple[float, ...] = (1.2, 2.0, 3.0)  # 정적 경유점(복귀점)까지 거리 [m] (속도 비례로 늘림)
    hold_fracs: Tuple[float, ...] = (0.0, 0.4, 0.7)  # [실용] 횡이동 시작을 늦추는 비율 (좁은 목 통과용)
    lat_time: float = 0.35        # 횡이동 구간 최소 길이 = max(0.8, v·lat_time) [m]
    plateau_pad: float = 0.08     # 경유점 유지 구간 앞뒤 여유 [m]

    # --- 식 (10) 방향 일관성 ---
    eta: float = 1.0              # η: 비교 지점 거리 [m]
    zeta: float = 0.35            # ζ: 허용 방향 차이 [rad]

    # --- 운동학 ---
    wheelbase: float = 0.33
    kappa_max: float = 1.15       # 조향 한계 tan(0.4189)/0.33 = 1.35 보다 약간 작게 [1/m]
    a_lat: float = 6.5            # 회피 경로 속도 계획용 횡가속 [m/s²]
    a_lat_feas: float = 9.0       # [실용] 삭제 기준: 지금 속도에서 a_dec 로 감속해도 이 횡가속을 넘으면 삭제 [m/s²]
    a_dec: float = 5.0            # 감속 한계 [m/s²]
    a_acc: float = 5.0            # 가속 한계 [m/s²]
    v_min: float = 1.0            # 경로 최소 속도 [m/s]
    squeeze_clear: float = 0.09   # 이보다 여유가 작으면 좁은 틈으로 보고 감속 [m]
    v_squeeze: float = 3.5        # 좁은 틈 속도 상한 [m/s]
    v_obs: float = 0.0            # [실용] 장애물 옆을 지나는 구간 속도 상한 [m/s] (0 이면 끔)
    obs_zone: float = 0.6         # 위 상한을 적용할 장애물 앞뒤 거리 [m]

    # --- 식 (11) 선택 비용 가중치 ---
    w_dev: float = 1.0            # 논문 식 (11): 직선 대비 최대 횡편차
    w_clear: float = 2.0          # [실용] 여유 부족 벌점
    w_prev: float = 1.5           # [실용] 직전 경로와의 차이
    w_kappa: float = 0.15         # [실용] 최대 곡률
    w_len: float = 0.05           # [실용] 레이스라인 이탈 길이

    # --- 직전 경로 이어붙이기 ---
    reuse_tol: float = 0.12       # 차량 d 가 직전 경로와 이만큼 이내면 직전 경로 위에서 출발 [m]
    commit_dist: float = 1.5      # 계층 유지 구간 시작이 이 거리 안이면 직전 통과 방향 고정 [m]
    w_keep: float = 0.15          # 직전 경로 재사용 보너스


@dataclass
class Obstacle:
    s: float          # 중심 s [m] (절대)
    d: float          # 중심 d [m]
    size: float       # 인지된 크기 [m]
    half: float = 0.0  # 계산된 반폭 (내부용)
    rel: float = 0.0   # 차량 기준 앞쪽 거리 (내부용)


@dataclass
class TrackRef:
    """전역 레이스라인 (0.1 m 근처 간격, 마지막 점 = 첫 점 제외)"""
    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    psi: np.ndarray
    kappa: np.ndarray
    v: np.ndarray          # 속도 배율이 적용된 레이스라인 속도
    d_left: np.ndarray
    d_right: np.ndarray
    length: float

    @property
    def n(self) -> int:
        return len(self.s)

    def index(self, s_abs: np.ndarray | float) -> np.ndarray:
        ds = self.length / self.n
        return (np.round(np.asarray(s_abs) % self.length / ds).astype(int)) % self.n

    def rel(self, s_abs, s0):
        """s0 기준 앞쪽 거리 (-L/2, L/2]"""
        L = self.length
        return (np.asarray(s_abs) - s0 + L / 2) % L - L / 2


@dataclass
class Waypoint:
    """동적 경유점: 계층 하나를 지날 때 차량 기준점이 유지할 d 와 그 s 구간"""
    layer: int
    d: float
    s_in: float       # 유지 구간 시작 (차량 기준 상대 s)
    s_out: float      # 유지 구간 끝
    kind: str         # 'gap' (식 4) | 'tangent' (식 5) | 'keep' [실용]
    side: str         # 'left' | 'right' | 'center'
    s_mid: float = 0.0  # 논문식 '점' 경유점의 s (차체 중앙이 장애물 중앙 옆에 오는 위치)


@dataclass(eq=False)
class Candidate:
    wps: Tuple[Waypoint, ...]
    eps: float
    ret: float
    s: np.ndarray = field(default=None)      # 상대 s
    d: np.ndarray = field(default=None)
    idx: np.ndarray = field(default=None)    # 전역 인덱스
    ok: bool = True
    reason: str = ''
    clear_obs: float = 9.0
    clear_wall: float = 9.0
    kappa_max: float = 0.0
    cost: float = 0.0
    sides: Tuple[str, ...] = ()


@dataclass
class PlanResult:
    ok: bool
    idx: np.ndarray = None         # 전역 웨이포인트 인덱스
    s: np.ndarray = None           # 절대 s
    d: np.ndarray = None
    x: np.ndarray = None
    y: np.ndarray = None
    psi: np.ndarray = None
    kappa: np.ndarray = None
    v: np.ndarray = None
    d_left: np.ndarray = None      # 경로 기준 왼쪽 경계까지 거리
    d_right: np.ndarray = None
    side: str = ''
    candidates: List[Candidate] = field(default_factory=list)
    waypoints: List[Waypoint] = field(default_factory=list)
    chosen: Optional[Candidate] = None
    fallback: bool = False
    min_clear: float = 9.0


# ----------------------------------------------------------------------------
# 유틸
# ----------------------------------------------------------------------------
def _bezier_segment(sa, da, ma, sb, db, mb, eps, n=40):
    """(sa,da) → (sb,db) 3차 베지어. 양 끝 기울기 ma, mb (dd/ds), 제어점 거리 eps·Δs (식 6, 7)."""
    D = sb - sa
    p0 = np.array([sa, da])
    p1 = np.array([sa + eps * D, da + ma * eps * D])
    p2 = np.array([sb - eps * D, db - mb * eps * D])
    p3 = np.array([sb, db])
    t = np.linspace(0.0, 1.0, n)[:, None]
    pts = ((1 - t) ** 3) * p0 + 3 * ((1 - t) ** 2) * t * p1 + 3 * (1 - t) * (t ** 2) * p2 + (t ** 3) * p3
    return pts[:, 0], pts[:, 1]


def _path_from_knots(knots, eps, s_grid):
    """knots: [(s, d, slope)] s 증가 순. 구간마다 베지어로 잇고 s_grid 위의 d 를 돌려준다."""
    ss, dd = [], []
    for (sa, da, ma), (sb, db, mb) in zip(knots[:-1], knots[1:]):
        if sb - sa < 1e-3:
            continue
        if abs(da - db) < 1e-6 and abs(ma) < 1e-6 and abs(mb) < 1e-6:
            s_seg = np.array([sa, sb]); d_seg = np.array([da, db])
        else:
            s_seg, d_seg = _bezier_segment(sa, da, ma, sb, db, mb, eps)
        ss.append(s_seg); dd.append(d_seg)
    s_all = np.concatenate(ss); d_all = np.concatenate(dd)
    order = np.argsort(s_all, kind='stable')
    s_all, d_all = s_all[order], d_all[order]
    s_u, keep = np.unique(s_all, return_index=True)
    d_u = d_all[keep]
    d = np.interp(s_grid, s_u, d_u, left=d_u[0], right=d_u[-1])
    return d


def _grad(y, x):
    """np.gradient 와 같은 중앙차분 (호출 부담을 줄인 버전)"""
    g = np.empty_like(y)
    g[1:-1] = (y[2:] - y[:-2]) / np.maximum(x[2:] - x[:-2], 1e-6)
    g[0] = (y[1] - y[0]) / max(x[1] - x[0], 1e-6)
    g[-1] = (y[-1] - y[-2]) / max(x[-1] - x[-2], 1e-6)
    return g


def _derivs(s, d):
    d1 = _grad(d, s)
    d2 = _grad(d1, s)
    return d1, d2


# ----------------------------------------------------------------------------
# 본체
# ----------------------------------------------------------------------------
class AdamPlanner:
    def __init__(self, track: TrackRef, params: Optional[AdamParams] = None):
        self.tr = track
        self.p = params or AdamParams()
        self.prev: Optional[PlanResult] = None     # 직전 선택 경로
        self.prev_sides: Tuple[str, ...] = ()

    def reset(self):
        self.prev = None
        self.prev_sides = ()

    # ---------------- 1. 장애물 정리 + 계층화 (식 3) ----------------
    def _prepare(self, obstacles: Sequence[Obstacle], s0: float) -> List[Obstacle]:
        p = self.p
        out = []
        for o in obstacles:
            rel = float(self.tr.rel(o.s, s0))
            if rel < -p.behind or rel > p.horizon:
                continue
            half = min(max(o.size / 2.0, p.obs_min_half), p.obs_max_half) + p.obs_inflate
            out.append(Obstacle(o.s, o.d, o.size, half, rel))
        out.sort(key=lambda o: o.rel)
        return out

    def _layers(self, obs: List[Obstacle]) -> List[List[Obstacle]]:
        """식 (3): 차량에 가까운 장애물부터, 이전 장애물 뒤끝과 γ 이내면 같은 계층."""
        p = self.p
        layers: List[List[Obstacle]] = []
        for o in obs:
            if layers:
                last = layers[-1]
                end = max(q.rel + q.half for q in last)
                if o.rel - o.half - end <= p.gamma:
                    last.append(o)
                    continue
            layers.append([o])
        return layers

    # ---------------- 2. 동적 경유점 (식 4, 5) ----------------
    def _bounds(self, s0, rel_a, rel_b):
        """s 구간 [rel_a, rel_b] 에서 가장 좁은 트랙 경계 (왼쪽 +, 오른쪽 -)"""
        rs = np.arange(rel_a, rel_b + 0.05, 0.1)
        idx = self.tr.index(s0 + rs)
        return float(np.min(self.tr.d_left[idx])), -float(np.min(self.tr.d_right[idx]))

    def _waypoints(self, layer: List[Obstacle], li: int, s0: float) -> List[Waypoint]:
        p = self.p
        a = min(o.rel - o.half for o in layer)       # 계층 s 범위 (장애물 기준)
        b = max(o.rel + o.half for o in layer)
        # 차량 기준점이 경유점 d 를 유지해야 하는 구간: 차 앞/뒤가 장애물과 겹치는 동안
        s_in = a - p.car_front - p.plateau_pad
        s_out = b + p.car_rear + p.plateau_pad
        s_mid = 0.5 * (a + b) - 0.5 * (p.car_front - p.car_rear)
        left_b, right_b = self._bounds(s0, a - 0.3, b + 0.3)
        lo_wall = right_b + p.c_wall + p.car_half_w      # 차량 기준점이 갈 수 있는 d 최소
        hi_wall = left_b - p.c_wall - p.car_half_w       # 최대

        # 장애물 구간을 d 로 정렬해 빈 공간(구간)을 만든다
        segs = sorted([(o.d - o.half, o.d + o.half) for o in layer])
        merged = []
        for lo, hi in segs:
            if merged and lo <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
            else:
                merged.append((lo, hi))

        need = p.car_half_w + p.c_min           # 장애물 면에서 기준점까지 최소 거리
        pref = p.car_half_w + p.c_pref          # 선호 거리 (식 5)
        wps: List[Waypoint] = []

        # 오른쪽 바깥 (벽 ~ 가장 오른쪽 장애물)
        r_edge = merged[0][0]
        lo, hi = lo_wall, r_edge - need
        if hi >= lo:
            d = max(r_edge - pref, (lo + hi) / 2.0) if r_edge - pref < lo else r_edge - pref
            d = min(max(d, lo), hi)
            wps.append(Waypoint(li, d, s_in, s_out, 'tangent', 'right', s_mid))
        # 사이 공간 (식 4): 중앙
        for (l0, h0), (l1, h1) in zip(merged[:-1], merged[1:]):
            gap_lo, gap_hi = h0 + need, l1 - need
            if gap_hi >= gap_lo:
                d = 0.5 * (h0 + l1)
                d = min(max(d, max(gap_lo, lo_wall)), min(gap_hi, hi_wall))
                if gap_lo <= d <= gap_hi and lo_wall <= d <= hi_wall:
                    wps.append(Waypoint(li, d, s_in, s_out, 'gap', 'center', s_mid))
        # 왼쪽 바깥
        l_edge = merged[-1][1]
        lo, hi = l_edge + need, hi_wall
        if hi >= lo:
            d = min(l_edge + pref, (lo + hi) / 2.0) if l_edge + pref > hi else l_edge + pref
            d = min(max(d, lo), hi)
            wps.append(Waypoint(li, d, s_in, s_out, 'tangent', 'left', s_mid))

        # [실용] 레이스라인(d=0)이 이미 충분히 비어 있으면 그대로 지나가는 경유점
        def free(dq):
            if not (lo_wall <= dq <= hi_wall):
                return False
            return all(dq <= l0 - pref or dq >= h0 + pref for l0, h0 in merged)
        if free(0.0) and not any(abs(w.d) < 0.05 for w in wps):
            wps.append(Waypoint(li, 0.0, s_in, s_out, 'keep', 'center', s_mid))
        return wps

    # ---------------- 3. 후보 경로 (식 6~9) ----------------
    def _start_state(self, s0, d0, slope0):
        """[실용] 차량이 직전 경로 근처면 직전 경로 위의 점·기울기에서 출발 (재계획 떨림 방지)"""
        p = self.p
        if self.prev is not None and self.prev.ok:
            rel = self.tr.rel(self.prev.s, s0)
            if rel[0] <= 0.0 <= rel[-1]:
                dp = float(np.interp(0.0, rel, self.prev.d))
                if abs(dp - d0) <= p.reuse_tol:
                    j = int(np.clip(np.searchsorted(rel, 0.0), 1, len(rel) - 1))
                    mp = (self.prev.d[j] - self.prev.d[j - 1]) / max(rel[j] - rel[j - 1], 1e-3)
                    return dp, float(np.clip(mp, -0.8, 0.8))
        return d0, float(np.clip(slope0, -0.6, 0.6))

    def _knots(self, d0, m0, wps: Sequence[Waypoint], ret, v0, hold=0.0, point=False):
        p = self.p
        knots = [(0.0, d0, m0)]
        s_cur, d_cur = 0.0, d0
        if hold > 0.0 and wps:
            # 첫 경유점까지 거리의 hold 비율만큼 현재 d 를 유지한 뒤 이동
            s_h = hold * (wps[0].s_mid if point else wps[0].s_in)
            if s_h > 0.4 and (wps[0].s_mid if point else wps[0].s_in) - s_h > 0.5:
                knots.append((s_h, d0, 0.0))
                s_cur = s_h
            else:
                return None
        min_trans = max(0.8, v0 * p.lat_time)
        for w in wps:
            if point:   # 논문 식 (6)~(9): 경유점을 한 점으로 (유지 구간 없이)
                s_in = s_out = max(w.s_mid, s_cur + 0.3)
                knots.append((s_in, w.d, 0.0))
                s_cur, d_cur = s_in, w.d
                continue
            s_in = w.s_in
            s_out = max(w.s_out, s_in + 0.05)
            # 직전 knot 와 너무 가까우면 유지 구간 시작을 뒤로 민다 (불가능하면 삭제 단계에서 걸러짐)
            if s_in < s_cur + 0.05:
                if abs(w.d - d_cur) < 0.03:
                    s_in = s_cur + 0.05
                else:
                    s_in = s_cur + 0.3
                s_out = max(s_out, s_in + 0.05)
            knots.append((s_in, w.d, 0.0))
            knots.append((s_out, w.d, 0.0))
            s_cur, d_cur = s_out, w.d
        trans_back = max(min_trans, abs(d_cur) / 0.35)   # 복귀 횡이동 길이 하한
        knots.append((s_cur + max(ret, trans_back), 0.0, 0.0))
        return knots

    def _make_candidates(self, layers_wps, d0, m0, v0):
        p = self.p
        cands = []
        # 식 (6)~(9): 1계층 경유점 하나 + (2계층) + (3계층) 조합 = case 1, 2, 3
        for combo in itertools.product(*layers_wps):
            for eps in p.eps_list:
                for r in p.return_lens:
                    for hold in p.hold_fracs:
                      for point in (False, True):
                        ret = r * max(1.0, v0 / 3.0)
                        kn = self._knots(d0, m0, combo, ret, v0, hold, point)
                        if kn is None:
                            continue
                        c = Candidate(wps=tuple(combo), eps=eps, ret=ret,
                                      sides=tuple(w.side if w.kind != 'keep' else 'keep' for w in combo))
                        c.hold = hold
                        c._knots = kn
                        cands.append(c)
        return cands

    # ---------------- 4. 삭제 (식 1, 10) + 평가 ----------------
    def _footprint_clearance(self, s, d, obs: List[Obstacle], s0):
        """차량 외곽 점들과 장애물(정사각형)·트랙 경계 사이 최소 여유. 반환: (장애물 여유[i], 경계 여유[i])"""
        p = self.p
        d1 = _grad(d, s)
        th = np.arctan(d1)
        c, sn = np.cos(th), np.sin(th)
        ls = np.array([-p.car_rear, 0.0, 0.5 * p.car_front, p.car_front])
        ws = np.array([-p.car_half_w, p.car_half_w])
        L, W = np.meshgrid(ls, ws)
        L = L.ravel(); W = W.ravel()
        ps = s[:, None] + L[None, :] * c[:, None] - W[None, :] * sn[:, None]
        pd = d[:, None] + L[None, :] * sn[:, None] + W[None, :] * c[:, None]
        clr_obs = np.full(len(s), 9.0)
        for o in obs:
            cheb = np.maximum(np.abs(ps - o.rel) - o.half, np.abs(pd - o.d) - o.half)
            clr_obs = np.minimum(clr_obs, cheb.min(axis=1))
        idx = self.tr.index(s0 + s)
        dl = self.tr.d_left[idx][:, None]
        dr = self.tr.d_right[idx][:, None]
        clr_wall = np.minimum(dl - pd, pd + dr).min(axis=1)
        return clr_obs, clr_wall

    def _evaluate(self, c: Candidate, obs, s0, v0, d0):
        p = self.p
        end = c._knots[-1][0]
        # 전역 인덱스에 맞춘 s 격자 (상대)
        i0 = int(self.tr.index(s0))
        n_pts = int(math.ceil(end / (self.tr.length / self.tr.n))) + 2
        gidx = (i0 + np.arange(-2, n_pts)) % self.tr.n
        srel = self.tr.rel(self.tr.s[gidx], s0)
        # wrap 보정 (단조 증가)
        srel = np.unwrap(srel, period=self.tr.length) if hasattr(np, 'unwrap') else srel
        d = _path_from_knots(c._knots, c.eps, srel)
        c.s, c.d, c.idx = srel, d, gidx
        return self._score(c, obs, s0, d0)

    def _score(self, c: Candidate, obs, s0, d0):
        p = self.p
        srel, d, gidx = c.s, c.d, c.idx
        end = srel[-1]
        # 곡률 (Frenet 근사: κ ≈ κ_ref + d'')
        d1, d2 = _derivs(srel, d)
        kap = self.tr.kappa[gidx] + d2
        c.kappa_max = float(np.max(np.abs(kap[srel >= 0.0]))) if np.any(srel >= 0.0) else 0.0
        if c.kappa_max > 1.4 * p.kappa_max and not getattr(c, 'is_prev', False):
            # 곡률이 크게 넘치면 외곽 검사 생략 (대체 후보로도 안 씀)
            c.ok, c.reason = False, 'kappa'
            c.clear_obs = c.clear_wall = -9.0
            c._clr = np.full(len(srel), -9.0)
            c.cost = 1e9
            return c

        # [실용] 속도를 고려한 곡률 검사: 지금 속도에서 최대 감속으로 줄여도 못 도는 경로는 삭제
        if not getattr(c, 'is_prev', False):
            fw = srel >= 0.0
            v_reach2 = np.maximum(c._v0 ** 2 - 2.0 * p.a_dec * srel[fw], p.v_min ** 2)
            c.dyn_excess = float(np.max(np.abs(kap[fw]) * v_reach2 - p.a_lat_feas)) if np.any(fw) else 0.0
        else:
            c.dyn_excess = 0.0

        clr_o, clr_w = self._footprint_clearance(srel, d, obs, s0)
        mask = srel >= -0.05
        c.clear_obs = float(clr_o[mask].min())
        c.clear_wall = float(clr_w[mask].min())
        c._clr = np.minimum(clr_o, clr_w)

        # 식 (1) 확장: 최소 여유 위반 → 삭제
        if c.clear_obs < p.c_min:
            c.ok, c.reason = False, 'obstacle'
        elif c.clear_wall < p.c_wall:
            c.ok, c.reason = False, 'bound'
        elif c.kappa_max > p.kappa_max:
            c.ok, c.reason = False, 'kappa'
        elif c.dyn_excess > 0.0:
            c.ok, c.reason = False, 'dyn'

        # 식 (11): 차량 - 정적 경유점 직선에서의 최대 횡편차
        line = d0 + (0.0 - d0) * np.clip(srel / max(end, 1e-3), 0, 1)
        dev = float(np.max(np.abs(d - line)[mask]))
        # [실용] 여유 부족 벌점, 직전 경로와 차이, 곡률, 레이스라인 이탈 길이
        clr = min(c.clear_obs, c.clear_wall + 0.05)
        pen_clear = max(0.0, p.c_pref - clr) / p.c_pref
        pen_prev = 0.0
        if self.prev is not None and self.prev.ok:
            prel = self.tr.rel(self.prev.s, s0)
            ov = (srel >= 0.0) & (srel <= prel[-1])
            if np.any(ov):
                dp = np.interp(srel[ov], prel, self.prev.d)
                pen_prev = float(np.mean(np.abs(d[ov] - dp)))
        off = float(np.sum(np.abs(d[mask]) > 0.05)) * 0.1
        c.cost = (p.w_dev * dev + p.w_clear * pen_clear + p.w_prev * pen_prev
                  + p.w_kappa * c.kappa_max + p.w_len * off)
        return c

    def _prev_candidate(self, obs, s0, v0, d0):
        """[실용] 직전 경로를 지금 위치에서 다시 평가한 후보 (직전 경로 유지)"""
        p = self.p
        if self.prev is None or not self.prev.ok or self.prev.chosen is None:
            return None
        prel = self.tr.rel(self.prev.s, s0)
        if prel[-1] < 1.0 or prel[0] > 0.0:
            return None
        if abs(float(np.interp(0.0, prel, self.prev.d)) - d0) > p.reuse_tol:
            return None
        old = self.prev.chosen
        c = Candidate(wps=old.wps, eps=old.eps, ret=old.ret, sides=old.sides)
        keep = prel >= -0.25
        c._knots = [(float(a), float(b), 0.0) for a, b in zip(prel[keep], self.prev.d[keep])]
        i0 = int(self.tr.index(s0))
        gidx = self.prev.idx[keep]
        c.s, c.d, c.idx = prel[keep], self.prev.d[keep], gidx
        c.is_prev = True
        c._v0 = v0
        c._obs_rel = [(o.rel - o.half, o.rel + o.half) for o in obs]
        self._score(c, obs, s0, d0)
        c.cost -= p.w_keep
        return c

    def _heading_check(self, c: Candidate, s0) -> bool:
        if getattr(c, 'is_prev', False):
            return True
        """식 (10): η 앞 지점의 진행 방향이 직전 경로와 ζ 이상 다르면 False"""
        p = self.p
        if self.prev is None or not self.prev.ok:
            return True
        prel = self.tr.rel(self.prev.s, s0)
        if not (prel[0] <= p.eta <= prel[-1]):
            return True
        def slope(ss, dd, at):
            j = int(np.clip(np.searchsorted(ss, at), 1, len(ss) - 1))
            return math.atan((dd[j] - dd[j - 1]) / max(ss[j] - ss[j - 1], 1e-3))
        return abs(slope(c.s, c.d, p.eta) - slope(prel, self.prev.d, p.eta)) <= p.zeta

    # ---------------- 속도 프로파일 ----------------
    def _speed(self, c: Candidate, kappa_xy, v0):
        p = self.p
        v_ref = self.tr.v[c.idx].copy()
        # 레이스라인이 이미 쓰는 횡가속(v_ref²|κ_ref|)은 인정하고, 회피로 늘어난 곡률만 a_lat 로 제한
        a_avail = np.maximum(p.a_lat, v_ref ** 2 * np.abs(self.tr.kappa[c.idx]))
        v_k = np.sqrt(a_avail / np.maximum(np.abs(kappa_xy), 1e-3))
        v = np.minimum(v_ref, v_k)
        v = np.where(c._clr < p.squeeze_clear, np.minimum(v, p.v_squeeze), v)
        if p.v_obs > 0.0 and getattr(c, '_obs_rel', None):
            near = np.zeros(len(v), dtype=bool)
            for a, b in c._obs_rel:
                near |= (c.s >= a - p.car_front - p.obs_zone) & (c.s <= b + p.car_rear + p.obs_zone)
            v = np.where(near, np.minimum(v, p.v_obs), v)
        v = np.maximum(v, p.v_min)
        ds = np.maximum(np.diff(c.s), 1e-3)
        for i in range(len(v) - 2, -1, -1):          # 뒤에서부터: 감속 한계
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * p.a_dec * ds[i]))
        # 가속 한계는 넣지 않는다: 차는 늘 경로 시작점 근처에 있어서, 여기서 현재 속도로 묶으면
        # 매 재계획마다 '현재 속도' 만 받아 가속을 못 한다. 가속은 컨트롤러/차량 한계가 맡는다.
        return v

    # ---------------- 메인 ----------------
    def plan(self, obstacles: Sequence[Obstacle], s0: float, d0: float, slope0: float, v0: float) -> PlanResult:
        p = self.p
        obs = self._prepare(obstacles, s0)
        if not obs:
            self.prev = None
            self.prev_sides = ()
            return PlanResult(ok=False)
        # 차량보다 앞에 있는 장애물만 계층화 (뒤에 걸친 것은 충돌 검사에만)
        ahead = [o for o in obs if o.rel + o.half > -p.car_rear]
        layers = self._layers(ahead)[:p.max_layers] if ahead else []
        if not layers:
            self.prev = None
            return PlanResult(ok=False)

        layers_wps = []
        all_wps = []
        for li, lay in enumerate(layers):
            w = self._waypoints(lay, li, s0)
            if not w:                    # 이 계층을 지날 길이 없음 → 앞 계층까지만 계획
                break
            layers_wps.append(w)
            all_wps += w
        if not layers_wps:
            return PlanResult(ok=False, waypoints=all_wps)

        ds, m0 = self._start_state(s0, d0, slope0)
        # [실용] 가까워진 계층은 직전에 고른 통과 방향만 남긴다 (앞에서 좌우를 바꾸면 늦다)
        if self.prev_sides:
            for li, wl in enumerate(layers_wps):
                if li >= len(self.prev_sides) or not wl or wl[0].s_in > p.commit_dist:
                    continue
                same = [w for w in wl if (w.side if w.kind != 'keep' else 'keep') == self.prev_sides[li]]
                if same:
                    layers_wps[li] = same
        cands = self._make_candidates(layers_wps, ds, m0, v0)
        obs_rel = [(o.rel - o.half, o.rel + o.half) for o in obs]
        for c in cands:
            c._v0 = v0
            c._obs_rel = obs_rel
            self._evaluate(c, obs, s0, v0, ds)
        prevc = self._prev_candidate(obs, s0, v0, ds)
        if prevc is not None:
            cands.append(prevc)

        alive = [c for c in cands if c.ok]
        # 식 (10): 방향 차이 큰 후보 삭제 (모두 지워지면 적용하지 않음)
        kept = [c for c in alive if self._heading_check(c, s0)]
        for c in alive:
            if c not in kept:
                c.ok, c.reason = False, 'heading'
        if not kept and alive:
            for c in alive:
                c.ok, c.reason = True, ''
            kept = alive
        # [실용] 직전에 고른 통과 방향 유지 보너스
        for c in kept:
            if self.prev_sides and c.sides[:1] == self.prev_sides[:1]:
                c.cost -= 0.08

        if prevc is not None and prevc.ok and prevc not in kept:
            kept.append(prevc)
        fallback = False
        if kept:
            best = min(kept, key=lambda c: c.cost)
        else:
            # 모든 후보가 삭제됨 → 곡률이 감당 가능한 후보 중 여유가 가장 큰 것을 저속으로 [실용]
            fallback = True
            pool = [c for c in cands if c.kappa_max <= 1.4 * p.kappa_max] or cands
            # 부딪히지 않는 후보가 있으면 그중 동역학 초과가 가장 작은 것, 없으면 여유가 가장 큰 것
            safe = [c for c in pool if c.clear_obs >= p.c_min and c.clear_wall >= p.c_wall]
            if safe:
                best = min(safe, key=lambda c: getattr(c, 'dyn_excess', 0.0))
            else:
                best = max(pool, key=lambda c: min(c.clear_obs, c.clear_wall + 0.05))

        res = self._finalize(best, s0, v0, cands, all_wps, fallback)
        self.prev = res
        self.prev_sides = best.sides
        return res

    def _finalize(self, c: Candidate, s0, v0, cands, wps, fallback) -> PlanResult:
        p = self.p
        tr = self.tr
        idx = c.idx
        psi_r = tr.psi[idx]
        x = tr.x[idx] - c.d * np.sin(psi_r)
        y = tr.y[idx] + c.d * np.cos(psi_r)
        dx = np.gradient(x); dy = np.gradient(y)
        ddx = np.gradient(dx); ddy = np.gradient(dy)
        psi = np.arctan2(dy, dx)
        kap = (dx * ddy - dy * ddx) / np.maximum((dx * dx + dy * dy) ** 1.5, 1e-9)
        kap = np.convolve(np.pad(kap, 1, mode='edge'), np.ones(3) / 3, mode='valid')
        v = self._speed(c, kap, v0)
        if fallback and min(c.clear_obs, c.clear_wall) < p.c_min:
            v = np.minimum(v, p.v_min)     # 부딪힐 수 있는 대체 경로는 아주 천천히
        side = c.sides[0] if c.sides else ''
        return PlanResult(
            ok=True, idx=idx, s=tr.s[idx], d=c.d, x=x, y=y, psi=psi, kappa=kap, v=v,
            d_left=tr.d_left[idx] - c.d, d_right=tr.d_right[idx] + c.d,
            side=side, candidates=cands, waypoints=wps, chosen=c, fallback=fallback,
            min_clear=min(c.clear_obs, c.clear_wall))
