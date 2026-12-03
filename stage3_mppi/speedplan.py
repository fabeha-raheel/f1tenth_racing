"""Race speed planner: "memorise the track" speed profile along the saved line.

Built once when a line is loaded (from geometry only, so it never depends on the speeds stored in
the CSV), then looked up every scan by the car's nearest waypoint:

  1. curvature kappa(s) of the closed line (circumscribed circle over ~1 m, smoothed)
  2. corner limit      v_lat(s) = sqrt(a_lat_eff / |kappa|), capped at v_max_line
  3. forward pass      v(s+ds)^2 <= v(s)^2 + 2 a_acc_avail ds   (how fast you can be after a corner)
  4. backward pass     v(s)^2    <= v(s+ds)^2 + 2 a_dec_avail ds (when you must start braking)
     a_*_avail shrink with the lateral accel already in use (friction ellipse).
  5. both passes go around the loop twice so the start/finish seam is consistent.

Online: v_cmd = profile at (nearest waypoint + v * latency), so the brake point is reached in time
even with sensor/actuator delay, then capped by a LiDAR check along the line ahead.
"""
import math

import numpy as np
from scipy.ndimage import gaussian_filter1d


def line_curvature(xy, span_m=1.0, smooth_m=1.0):
    """Signed curvature (1/m, + = left) of a closed, roughly uniformly sampled line."""
    xy = np.asarray(xy, dtype=float)
    seg = np.hypot(*(np.roll(xy, -1, 0) - xy).T)
    ds = max(float(np.median(seg)), 1e-3)
    k = max(1, int(round(0.5 * span_m / ds)))
    a, b, c = np.roll(xy, k, 0), xy, np.roll(xy, -k, 0)
    ab, bc, ac = b - a, c - b, c - a
    cross = ab[:, 0] * bc[:, 1] - ab[:, 1] * bc[:, 0]
    den = np.hypot(*ab.T) * np.hypot(*bc.T) * np.hypot(*ac.T) + 1e-9
    kap = 2.0 * cross / den
    sig = max(smooth_m / ds, 0.5)
    return gaussian_filter1d(kap, sig, mode="wrap"), seg


def _passes(vlim, kap, seg, a_acc, a_dec, a_lat, floor):
    """Forward/backward accel passes on a closed loop (two laps each, seam-consistent)."""
    n = len(vlim)
    v = vlim.copy()

    def avail(a, vi, ki):
        r = vi * vi * abs(ki) / a_lat
        return a * max(math.sqrt(max(1.0 - r * r, 0.0)), floor)

    for _ in range(2):                                   # forward: acceleration limit
        for i in range(n):
            j = (i + 1) % n
            vj = math.sqrt(v[i] * v[i] + 2.0 * avail(a_acc, v[i], kap[i]) * seg[i])
            if vj < v[j]:
                v[j] = vj
    for _ in range(2):                                   # backward: braking limit
        for i in range(n - 1, -1, -1):
            j = (i + 1) % n
            vi = math.sqrt(v[j] * v[j] + 2.0 * avail(a_dec, v[j], kap[j]) * seg[i])
            if vi < v[i]:
                v[i] = vi
    return v


class SpeedPlanner:
    def __init__(self, xy, p, scale=1.0):
        """scale: practice-calibrated speed scale. It scales corner speeds only (a_lat * scale^2),
        so straights still reach v_max_line."""
        self.p = p
        self.xy = np.asarray(xy, dtype=float)
        self.n = len(self.xy)
        self.scale = float(scale)
        self.a_lat_eff = p.a_lat * self.scale ** 2
        kap, seg = line_curvature(self.xy, p.plan_kappa_span, p.plan_kappa_smooth)
        self.kappa = kap
        self.seg = seg
        self.s = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
        self.length = float(seg.sum())
        self.zone = np.ones(self.n)          # per-waypoint grip factor, < 1 around crash spots
        self._build()

    def _build(self):
        p, kap, seg = self.p, self.kappa, self.seg
        a_lat = self.a_lat_eff * self.zone
        self.vlat = np.minimum(p.v_max_line, np.sqrt(a_lat / np.maximum(np.abs(kap), 1e-4)))
        self.vlat = np.minimum(self.vlat, p.v_max_line * np.sqrt(self.zone))
        a_dec = p.plan_a_dec * min(1.0, max(self.scale, 0.6))
        self.v = np.maximum(_passes(self.vlat, kap, seg, p.plan_a_acc, a_dec, self.a_lat_eff,
                                    p.plan_fric_floor), p.plan_v_min)
        self.v_mean = float(np.sum(self.v * seg) / self.length)

    def slow_zone(self, i, factor=None):
        """A crash near waypoint i: lower the grip used from zone_back m before it to zone_fwd m after it
        (the braking pass then starts earlier). Only this stretch gets slower, not the whole lap."""
        p = self.p
        ds = self.length / self.n
        idx = (i + np.arange(-int(p.zone_back / ds), int(p.zone_fwd / ds) + 1)) % self.n
        f = p.zone_factor if factor is None else factor
        self.zone[idx] = np.maximum(self.zone[idx] * f, p.zone_min)
        self._build()
        return float(self.zone[i])

    def summary(self):
        t = float(np.sum(self.seg / np.maximum(self.v, 0.1)))
        return (f"speed plan: {self.length:.0f} m, v {self.v.min():.1f}..{self.v.max():.1f} m/s, "
                f"a_lat {self.a_lat_eff:.1f}, est lap {t:.1f} s")

    def index_ahead(self, i, dist):
        """Waypoint index about dist metres past waypoint i."""
        steps = int(round(max(dist, 0.0) / max(self.length / self.n, 1e-3)))
        return (i + steps) % self.n

    def speed(self, i, v_now):
        """Profile speed for a car whose nearest waypoint is i, compensating for latency."""
        j = self.index_ahead(i, max(v_now, 0.0) * self.p.plan_latency)
        return float(self.v[j])


def line_free_distance(line_xy, i, pose, ranges, angles, range_max, p, max_dist):
    """How far along the saved line (from waypoint i) the LiDAR sees no obstacle within
    plan_line_clear of the line. Points the LiDAR can not see count as free (the line was driven).
    Returns the free distance in metres, capped at the LiDAR range."""
    n = len(line_xy)
    ds = max(float(np.hypot(*(line_xy[(i + 1) % n] - line_xy[i]))), 0.05)
    m = int(max_dist / ds) + 1
    idx = (i + np.arange(0, m, 2)) % n
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = line_xy[idx, 0] - x, line_xy[idx, 1] - y
    bx, by = c * dx + s * dy, -s * dx + c * dy
    sarr = np.arange(0, m, 2) * ds
    ok = np.isfinite(ranges) & (ranges > 0.03) & (ranges < 0.98 * range_max)
    if not ok.any():
        return min(max_dist, 0.98 * float(range_max))
    hx = ranges[ok] * np.cos(angles[ok])
    hy = ranges[ok] * np.sin(angles[ok])
    # nearest LiDAR hit to each line point (brute force: ~40 x 1000, < 1 ms)
    d2 = (bx[:, None] - hx[None, :]) ** 2 + (by[:, None] - hy[None, :]) ** 2
    near = np.sqrt(d2.min(axis=1))
    bad = np.nonzero((near < p.plan_line_clear) & (sarr > 0.2))[0]
    free = float(sarr[bad[0]]) if len(bad) else max_dist
    # beyond the LiDAR range nothing is known: never plan to stop farther away than we can see
    return min(free, 0.98 * float(range_max))
