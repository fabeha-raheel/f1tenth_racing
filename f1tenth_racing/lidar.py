"""LiDAR scan -> local occupancy + distance field in the base_link (rear axle) frame."""
import numpy as np

from .raster import Raster, esdf


class LocalGrid:
    def __init__(self, p):
        self.p = p
        self.res = p.grid_res
        self.x0, x1 = p.grid_x
        self.y0, y1 = p.grid_y
        self.nx = int(round((x1 - self.x0) / self.res))
        self.ny = int(round((y1 - self.y0) / self.res))
        self.dist = Raster(np.full((self.nx, self.ny), p.esdf_cap), self.x0, self.y0, self.res,
                           frame=(0.0, 0.0, 0.0), fill=p.esdf_cap)
        self.hits = np.zeros((0, 2))       # base_link frame
        self.pose = None                   # rear-axle pose the scan belongs to
        self.ranges = None
        self.angles = None
        self.rmax = 25.0

    def update(self, ranges, angles, rmax, pose):
        """pose: (x, y, yaw) of the rear axle when the scan was taken."""
        lx = self.p.veh.lidar_dx
        self.ranges, self.angles, self.rmax, self.pose = ranges, angles, rmax, pose
        ok = np.isfinite(ranges) & (ranges > 0.05) & (ranges < 0.98 * rmax)
        r, a = ranges[ok], angles[ok]
        hx = lx + r * np.cos(a)
        hy = r * np.sin(a)
        self.hits = np.column_stack([hx, hy])
        ix = np.floor((hx - self.x0) / self.res).astype(np.int64)
        iy = np.floor((hy - self.y0) / self.res).astype(np.int64)
        m = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        free = np.ones((self.nx, self.ny), dtype=bool)
        free[ix[m], iy[m]] = False
        self.dist.data = esdf(free, self.res, self.p.esdf_cap)
        self.dist.set_frame(pose)

    def visible_free(self, bx, by):
        """True where a body-frame point lies in front of the LiDAR return along its beam."""
        if self.ranges is None:
            return np.ones(np.shape(bx), dtype=bool)
        lx = self.p.veh.lidar_dx
        r = np.where(np.isfinite(self.ranges) & (self.ranges > 0.05), np.minimum(self.ranges, self.rmax), self.rmax)
        dx, dy = bx - lx, by
        a = np.arctan2(dy, dx)
        d = np.hypot(dx, dy)
        k = np.clip(np.searchsorted(self.angles, a), 1, len(self.angles) - 1)
        rb = np.minimum(r[k], r[k - 1])
        fov = (a >= self.angles[0]) & (a <= self.angles[-1])
        return (fov & (d <= rb - 0.15)) | (np.hypot(bx, by) < 0.6)

    def hits_world(self):
        if self.pose is None or len(self.hits) == 0:
            return np.zeros((0, 2))
        x, y, yaw = self.pose
        c, s = np.cos(yaw), np.sin(yaw)
        hx, hy = self.hits[:, 0], self.hits[:, 1]
        return np.column_stack([x + c * hx - s * hy, y + s * hx + c * hy])
