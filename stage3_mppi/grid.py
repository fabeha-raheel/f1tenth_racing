"""Local costmap: LiDAR endpoints -> occupancy -> Euclidean distance field (ESDF), in the body frame."""
import numpy as np
from scipy.ndimage import distance_transform_edt


class LocalGrid:
    def __init__(self, p):
        self.p = p
        self.x0, x1 = p.grid_x
        self.y0, y1 = p.grid_y
        self.res = p.grid_res
        self.nx = int(round((x1 - self.x0) / self.res))
        self.ny = int(round((y1 - self.y0) / self.res))
        self.esdf = np.full((self.nx, self.ny), p.esdf_max)
        self.scan = None            # last (ranges, angles, range_max), for visibility checks

    def update(self, ranges, angles, range_max):
        self.scan = (ranges, angles, range_max)
        ok = np.isfinite(ranges) & (ranges > 0.03) & (ranges < 0.98 * range_max)
        r = ranges[ok]
        a = angles[ok]
        ix = np.floor((r * np.cos(a) - self.x0) / self.res).astype(np.int64)
        iy = np.floor((r * np.sin(a) - self.y0) / self.res).astype(np.int64)
        m = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        if not m.any():
            self.esdf = np.full((self.nx, self.ny), self.p.esdf_max)
            return
        occ = np.zeros((self.nx, self.ny), dtype=bool)
        occ[ix[m], iy[m]] = True
        self.esdf = np.minimum(distance_transform_edt(~occ) * self.res, self.p.esdf_max)

    def clearance(self, x, y):
        """Distance to the nearest LiDAR hit; esdf_max outside the grid (unknown counts as free)."""
        ix = np.floor((x - self.x0) / self.res).astype(np.int64)
        iy = np.floor((y - self.y0) / self.res).astype(np.int64)
        inside = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        v = self.esdf[np.clip(ix, 0, self.nx - 1), np.clip(iy, 0, self.ny - 1)]
        return np.where(inside, v, self.p.esdf_max)


def side_clearance(ranges, angles, range_max, cap=5.0, lo=0.87, hi=2.27):
    """Free distance to the left and to the right of the car (perpendicular, beams 50..130 deg)."""
    r = np.where(np.isfinite(ranges) & (ranges < 0.98 * range_max), ranges, cap)
    out = []
    for sign in (1.0, -1.0):
        m = (sign * angles > lo) & (sign * angles < hi)
        if not m.any():
            out.append(cap)
        else:
            out.append(min(cap, float(np.min(r[m] * np.abs(np.sin(angles[m]))))))
    return out[0], out[1]


def wall_gaps(ranges, angles, range_max, look, min_angle=0.6):
    """Lateral distance (m) from the car's centre line to the nearest LiDAR hit on the left and on the
    right, over the next `look` metres (and 0.3 m behind). Beams within min_angle of straight ahead are
    ignored, so a wall that the car is turning in front of does not count as a side wall."""
    ok = np.isfinite(ranges) & (ranges > 0.03) & (ranges < 0.98 * range_max) & (np.abs(angles) > min_angle)
    x = ranges[ok] * np.cos(angles[ok])
    y = ranges[ok] * np.sin(angles[ok])
    m = (x > -0.3) & (x < look)
    yl, yr = y[m & (y > 0)], -y[m & (y < 0)]
    return (float(yl.min()) if len(yl) else 9.0), (float(yr.min()) if len(yr) else 9.0)
