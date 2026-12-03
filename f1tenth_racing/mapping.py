"""Global occupancy map built from LiDAR + odometry while the car drives its first lap, and the
loop-closure test that says when one full lap has been seen."""
import math

import numpy as np


class GlobalMap:
    """Hit / free counters on a fixed square grid centred on the start pose."""

    def __init__(self, p, center):
        self.p = p
        self.res = p.map_res
        self.n = int(round(p.map_size / self.res))
        self.x0 = center[0] - 0.5 * self.n * self.res
        self.y0 = center[1] - 0.5 * self.n * self.res
        self.hits = np.zeros((self.n, self.n), dtype=np.uint8)     # saturating counters
        self.free = np.zeros((self.n, self.n), dtype=np.uint8)
        self.lo = np.array([self.n, self.n])
        self.hi = np.array([0, 0])
        self._rr = None

    def _idx(self, x, y):
        ix = np.floor((x - self.x0) / self.res).astype(np.int64)
        iy = np.floor((y - self.y0) / self.res).astype(np.int64)
        m = (ix >= 0) & (ix < self.n) & (iy >= 0) & (iy < self.n)
        return ix[m], iy[m]

    def integrate(self, pose, ranges, angles, rmax, free_range=12.0, beam_step=2):
        """pose: rear-axle (x, y, yaw)."""
        x, y, yaw = pose
        lx = self.p.veh.lidar_dx
        ox, oy = x + lx * math.cos(yaw), y + lx * math.sin(yaw)
        r = np.where(np.isfinite(ranges), ranges, rmax)
        hit = (r > 0.05) & (r < 0.98 * rmax)
        a = angles + yaw
        ca, sa = np.cos(a), np.sin(a)
        ix, iy = self._idx(ox + r[hit] * ca[hit], oy + r[hit] * sa[hit])
        if len(ix):
            _bump(self.hits, ix * self.n + iy)
            self.lo = np.minimum(self.lo, [ix.min(), iy.min()])
            self.hi = np.maximum(self.hi, [ix.max(), iy.max()])
        # free space along every beam_step-th beam, up to the return (minus a little) or free_range
        b = slice(None, None, beam_step)
        rf = np.minimum(np.where(hit, r - 0.12, 0.98 * rmax), free_range)[b]
        if self._rr is None:
            self._rr = np.arange(0.0, free_range, 0.7 * self.res)
        rr = self._rr
        m = rr[None, :] < rf[:, None]
        px = ox + rr[None, :] * ca[b][:, None]
        py = oy + rr[None, :] * sa[b][:, None]
        fx, fy = self._idx(px[m], py[m])
        if len(fx):
            _bump(self.free, fx * self.n + fy)

    def crop(self, pad=2.0):
        """Arrays (hits, free) cut to the seen area, and their origin."""
        k = int(pad / self.res)
        lo = np.maximum(self.lo - k, 0)
        hi = np.minimum(self.hi + k + 1, self.n)
        if np.any(hi <= lo):
            return None
        sl = (slice(lo[0], hi[0]), slice(lo[1], hi[1]))
        return (self.hits[sl].copy(), self.free[sl].copy(),
                self.x0 + lo[0] * self.res, self.y0 + lo[1] * self.res)


def _bump(arr, flat):
    """+1 (saturating at 250) once per scan for every cell in flat."""
    u = np.unique(flat)
    h = arr.flat[u]
    arr.flat[u] = h + (h < 250)


class LoopDetector:
    """Records the driven path; a lap is closed when the car crosses the start gate forwards after
    driving at least loop_min_dist (gate: line through the start, across the start heading)."""

    def __init__(self, p, start_pose):
        self.p = p
        self.x0, self.y0, yaw = start_pose
        self.tx, self.ty = math.cos(yaw), math.sin(yaw)
        self.path = [(self.x0, self.y0)]
        self.dist = 0.0
        self.prev_long = 0.0
        self.closed = False

    def update(self, x, y):
        lx, ly = self.path[-1]
        d = math.hypot(x - lx, y - ly)
        if d < 0.05:
            return False
        self.dist += d
        self.path.append((x, y))
        dx, dy = x - self.x0, y - self.y0
        lon = dx * self.tx + dy * self.ty
        lat = -dx * self.ty + dy * self.tx
        crossed = self.prev_long < 0.0 <= lon and abs(lat) < 6.0
        self.prev_long = lon
        if crossed and self.dist > self.p.loop_min_dist:
            self.closed = True
        return self.closed

    def loop(self):
        return np.asarray(self.path, dtype=float)
