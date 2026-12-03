"""Small raster helpers shared by the local LiDAR grid, the global map and the path fields.

A Raster is a 2-D array in some frame; `frame` = (px, py, yaw) of that frame in the world (None =
the world itself). sample(x, y) takes world coordinates (any array shape) and is O(n)."""
import math

import numpy as np
from scipy.ndimage import distance_transform_edt


class Raster:
    def __init__(self, data, x0, y0, res, frame=None, fill=0.0):
        self.data = data
        self.x0, self.y0, self.res = float(x0), float(y0), float(res)
        self.nx, self.ny = data.shape
        self.fill = fill
        self.set_frame(frame)

    def set_frame(self, frame):
        self.frame = frame
        if frame is None:
            self._c, self._s, self._px, self._py = 1.0, 0.0, 0.0, 0.0
        else:
            self._px, self._py = float(frame[0]), float(frame[1])
            self._c, self._s = math.cos(frame[2]), math.sin(frame[2])

    def to_frame(self, x, y):
        if self.frame is None:
            return x, y
        dx, dy = x - self._px, y - self._py
        return self._c * dx + self._s * dy, -self._s * dx + self._c * dy

    def cells(self, x, y):
        fx, fy = self.to_frame(x, y)
        ix = np.floor((fx - self.x0) / self.res).astype(np.int64)
        iy = np.floor((fy - self.y0) / self.res).astype(np.int64)
        inside = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        return np.clip(ix, 0, self.nx - 1), np.clip(iy, 0, self.ny - 1), inside

    def sample(self, x, y):
        ix, iy, inside = self.cells(x, y)
        return np.where(inside, self.data[ix, iy], self.fill)

    def centers(self):
        cx = self.x0 + (np.arange(self.nx) + 0.5) * self.res
        cy = self.y0 + (np.arange(self.ny) + 0.5) * self.res
        return cx, cy


def esdf(free, res, cap=None):
    """Distance (m) from every free cell to the nearest non-free cell (0 on non-free cells)."""
    d = distance_transform_edt(free) * res
    return d if cap is None else np.minimum(d, cap)


class PathField:
    """Nearest-point lookup for a polyline through a raster of point indices.

    pts (N,2) are in the raster's frame coordinates (world for the global track, base_link for the
    local reactive path); queries are in world coordinates. The index raster is built with one
    Euclidean distance transform, so a query is O(1) per point instead of O(N)."""

    def __init__(self, pts, closed, x0, y0, nx, ny, res, frame=None, max_dist=None, valid=None):
        pts = np.asarray(pts, dtype=float)
        self.N = len(pts)
        self.closed = closed
        seg = np.diff(np.vstack([pts, pts[:1]]) if closed else pts, axis=0)
        ds = np.hypot(seg[:, 0], seg[:, 1])
        if not closed:
            ds = np.append(ds, ds[-1] if len(ds) else 0.1)
        self.ds = np.maximum(ds, 1e-6)
        self.s = np.concatenate([[0.0], np.cumsum(self.ds)[:-1]])
        self.length = float(self.ds.sum()) if closed else float(self.s[-1])
        nxt = np.roll(pts, -1, 0) if closed else np.vstack([pts[1:], 2 * pts[-1:] - pts[-2:-1]])
        prv = np.roll(pts, 1, 0) if closed else np.vstack([2 * pts[:1] - pts[1:2], pts[:-1]])
        t = nxt - prv
        t /= np.hypot(t[:, 0], t[:, 1])[:, None] + 1e-9
        self.pts = pts
        self.t = t
        self.n = np.column_stack([-t[:, 1], t[:, 0]])
        self.psi = np.arctan2(t[:, 1], t[:, 0])

        # rasterise the polyline densely, then nearest-index by EDT
        sub = 4
        k = np.repeat(np.arange(self.N), sub)
        f = np.tile(np.arange(sub) / sub, self.N)
        nxt_pts = nxt if closed else np.vstack([pts[1:], pts[-1:]])
        P = pts[k] + f[:, None] * (nxt_pts[k] - pts[k])
        ix = np.floor((P[:, 0] - x0) / res).astype(np.int64)
        iy = np.floor((P[:, 1] - y0) / res).astype(np.int64)
        m = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        seed = np.full((nx, ny), -1, dtype=np.int32)
        seed[ix[m], iy[m]] = k[m]
        if not m.any():
            idx = np.full((nx, ny), -1, dtype=np.int32)
        else:
            dist, (ii, jj) = distance_transform_edt(seed < 0, return_indices=True)
            idx = seed[ii, jj]
            if max_dist is not None:
                idx[dist * res > max_dist] = -1
        if valid is not None:
            idx[~valid] = -1
        self.raster = Raster(idx, x0, y0, res, frame=frame, fill=-1)

    def set_frame(self, frame):
        self.raster.set_frame(frame)

    def lookup(self, x, y):
        """World x, y -> (index, s along the line, signed lateral offset e (left +), ok mask).
        Points with no nearby line get index 0 and ok False."""
        ix, iy, inside = self.raster.cells(x, y)
        idx = self.raster.data[ix, iy]
        ok = inside & (idx >= 0)
        idx = np.where(ok, idx, 0)
        fx, fy = self.raster.to_frame(x, y)
        dx = fx - self.pts[idx, 0]
        dy = fy - self.pts[idx, 1]
        e = dx * self.n[idx, 0] + dy * self.n[idx, 1]
        along = dx * self.t[idx, 0] + dy * self.t[idx, 1]
        return idx, self.s[idx] + along, e, ok
