"""LiDAR obstacle detection and tracking (no Ground Truth).

1. Scan points are moved to the map frame with the particle-filter pose.
2. Points that are far from every wall of the known map and inside the track are
   "unexplained" points: candidates for obstacles.
3. Consecutive candidate beams are grouped with the Adaptive Breakpoint Detector.
4. Clusters are tracked in Frenet coordinates. Obstacles are static, so the extent of
   a track grows as more of its outline is seen, and a confirmed track is kept while
   it is occluded; it is removed only when the scan sees free space where it was.

References:
  G. A. Borges, M.-J. Aldon, "Line extraction in 2D range images for mobile robotics",
  J. Intelligent and Robotic Systems 40, 2004 (Adaptive Breakpoint Detector).
  N. Baumann et al., "ForzaETH Race Stack", J. Field Robotics 2024 (map-based
  LiDAR detection + Frenet tracking for F1TENTH).
"""
import numpy as np


class Obstacle:
    _next_id = 0

    def __init__(self, s_pts, d_pts, track):
        self.id = Obstacle._next_id
        Obstacle._next_id += 1
        self.track = track
        self.s_ref = float(s_pts[0])          # anchor for wrap-safe s arithmetic
        rel = track.ds_signed(s_pts, self.s_ref)
        self.s_lo, self.s_hi = float(rel.min()), float(rel.max())
        self.d_lo, self.d_hi = float(d_pts.min()), float(d_pts.max())
        self.hits = 1
        self.misses = 0
        self.confirmed = False
        self._square()

    def _square(self):
        """The LiDAR sees only the faces turned towards the car (e.g. only the back face, so
        the length along the track looks almost zero). Assume the hidden length is at least
        the visible width. The width itself is seen well from behind and is not inflated."""
        es, ed = self.s_hi - self.s_lo, self.d_hi - self.d_lo
        if es < ed:
            c = 0.5 * (self.s_lo + self.s_hi)
            self.s_lo, self.s_hi = c - ed / 2, c + ed / 2

    # wrap-safe centre
    @property
    def s_center(self):
        return float(self.track.wrap_s(self.s_ref + 0.5 * (self.s_lo + self.s_hi)))

    @property
    def d_center(self):
        return 0.5 * (self.d_lo + self.d_hi)

    @property
    def s_start(self):
        return float(self.track.wrap_s(self.s_ref + self.s_lo))

    @property
    def s_end(self):
        return float(self.track.wrap_s(self.s_ref + self.s_hi))

    def distance(self, s, d):
        ds = self.track.ds_signed(s, self.s_center)
        half = 0.5 * (self.s_hi - self.s_lo)
        es = max(abs(ds) - half, 0.0)
        ed = max(self.d_lo - d, d - self.d_hi, 0.0)
        return np.hypot(es, ed)

    def merge(self, s_pts, d_pts, max_size, shrink=0.1):
        """Grow immediately to new evidence, shrink slowly towards the current view.

        A pure union of all points ever seen would grow with every localisation error;
        a pure current view would forget the sides that are no longer visible.
        """
        rel = self.track.ds_signed(s_pts, self.s_ref)
        cur = (float(rel.min()), float(rel.max()), float(d_pts.min()), float(d_pts.max()))
        old = (self.s_lo, self.s_hi, self.d_lo, self.d_hi)
        s_lo = min(cur[0], old[0] + shrink * (cur[0] - old[0]))
        s_hi = max(cur[1], old[1] + shrink * (cur[1] - old[1]))
        d_lo = min(cur[2], old[2] + shrink * (cur[2] - old[2]))
        d_hi = max(cur[3], old[3] + shrink * (cur[3] - old[3]))
        # never let noise grow an obstacle beyond a plausible size: keep the centre
        if s_hi - s_lo > max_size:
            c = 0.5 * (s_lo + s_hi); s_lo, s_hi = c - max_size / 2, c + max_size / 2
        if d_hi - d_lo > max_size:
            c = 0.5 * (d_lo + d_hi); d_lo, d_hi = c - max_size / 2, c + max_size / 2
        self.s_lo, self.s_hi, self.d_lo, self.d_hi = s_lo, s_hi, d_lo, d_hi
        self.hits += 1
        self._square()
        self.misses = 0


class ObstacleDetector:
    def __init__(self, occ_map, track, params=None):
        p = dict(
            laser_offset=0.27,
            max_range=10.0,         # only look this far (see following obstacles early)
            wall_dist=0.22,         # point must be this far from every map wall [m]
            track_margin=0.05,      # point must be inside the track bounds by this
            abd_lambda=np.deg2rad(10.0),
            abd_sigma=0.03,
            min_points=3,
            max_size=0.7,           # largest plausible obstacle extent [m]
            shrink=0.1,             # how fast an extent shrinks back to the current view
            assoc_dist=0.5,
            confirm_hits=3,
            miss_limit=12,          # scans showing free space before deleting
        )
        if params:
            p.update(params)
        self.p = p
        self.map = occ_map
        self.track = track
        self.obstacles = []

    def detect(self, ranges, angle_min, angle_inc, x, y, th):
        """Returns list of clusters, each (s_pts, d_pts, xs, ys)."""
        p = self.p
        r = np.asarray(ranges, float)
        n = len(r)
        ang = angle_min + np.arange(n) * angle_inc
        valid = np.isfinite(r) & (r > 0.05) & (r < p['max_range'])
        lx = x + p['laser_offset'] * np.cos(th)
        ly = y + p['laser_offset'] * np.sin(th)
        px = lx + r * np.cos(th + ang)
        py = ly + r * np.sin(th + ang)
        cand = valid.copy()
        cand[valid] = self.map.dist_at(px[valid], py[valid]) > p['wall_dist']
        idx = np.nonzero(cand)[0]
        if len(idx) == 0:
            return []
        s, d = self.track.to_frenet(px[idx], py[idx])
        dl = self.track.interp(self.track.d_left, s)
        dr = self.track.interp(self.track.d_right, s)
        inside = (d < dl - p['track_margin']) & (d > -dr + p['track_margin'])
        idx, s, d = idx[inside], s[inside], d[inside]
        if len(idx) == 0:
            return []

        # adaptive breakpoint clustering over consecutive candidate beams
        clusters = []
        start = 0
        for k in range(1, len(idx) + 1):
            split = k == len(idx)
            if not split:
                i0, i1 = idx[k - 1], idx[k]
                gap = np.hypot(px[i1] - px[i0], py[i1] - py[i0])
                dphi = (i1 - i0) * angle_inc
                rmin = min(r[i0], r[i1])
                d_max = rmin * np.sin(dphi) / max(np.sin(p['abd_lambda'] - dphi), 1e-3) \
                    + 3 * p['abd_sigma']
                split = (i1 - i0 > 3) or gap > d_max
            if split:
                sel = slice(start, k)
                if k - start >= p['min_points']:
                    ii = idx[sel]
                    ext = np.hypot(px[ii].max() - px[ii].min(), py[ii].max() - py[ii].min())
                    if ext <= p['max_size'] + 0.2:
                        clusters.append((s[sel], d[sel], px[ii], py[ii]))
                start = k
        return clusters

    def update(self, ranges, angle_min, angle_inc, x, y, th):
        p = self.p
        clusters = self.detect(ranges, angle_min, angle_inc, x, y, th)
        seen = set()
        for s_pts, d_pts, _, _ in clusters:
            sc, dc = float(np.mean(s_pts)), float(np.mean(d_pts))
            best, best_dist = None, p['assoc_dist']
            for ob in self.obstacles:
                dist = ob.distance(sc, dc)
                if dist < best_dist:
                    best, best_dist = ob, dist
            if best is None:
                best = Obstacle(s_pts, d_pts, self.track)
                self.obstacles.append(best)
            else:
                best.merge(s_pts, d_pts, p['max_size'], p['shrink'])
            seen.add(best.id)
            if best.hits >= p['confirm_hits']:
                best.confirmed = True

        # free-space check for tracks that were not seen in this scan
        r = np.asarray(ranges, float)
        lx = x + p['laser_offset'] * np.cos(th)
        ly = y + p['laser_offset'] * np.sin(th)
        keep = []
        for ob in self.obstacles:
            if ob.id not in seen:
                ox, oy = self.track.to_cart(ob.s_center, ob.d_center)
                dx, dy = float(ox) - lx, float(oy) - ly
                dist = np.hypot(dx, dy)
                bearing = np.arctan2(dy, dx) - th
                bearing = (bearing + np.pi) % (2 * np.pi) - np.pi
                i = int(round((bearing - angle_min) / angle_inc))
                if 0 <= i < len(r) and dist < p['max_range']:
                    lo, hi = max(i - 2, 0), min(i + 3, len(r))
                    beam = np.nanmin(r[lo:hi])
                    if beam > dist + 0.4:      # the scan passes through where it was
                        ob.misses += 1
                if not ob.confirmed:
                    ob.misses += 1
            limit = p['miss_limit'] if ob.confirmed else 3
            if ob.misses <= limit:
                keep.append(ob)
        self.obstacles = keep
        return [ob for ob in self.obstacles if ob.confirmed]
