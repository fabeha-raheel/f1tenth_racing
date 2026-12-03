"""LiDAR-only local path for the mapping lap (and as fallback): the clearance-weighted shortest path
through the free space the LiDAR actually saw, to the reachable cell farthest along it. It turns
into a sharp corner instead of aiming at the outer wall. Output is a Reference for MPPI."""
import math

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .mppi import Reference
from .raster import PathField


class _Graph:
    def __init__(self, nx, ny, res):
        ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        src, dst, ln = [], [], []
        for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
            m = (ii + di < nx) & (jj + dj >= 0) & (jj + dj < ny)
            a = ii[m] * ny + jj[m]
            b = (ii[m] + di) * ny + jj[m] + dj
            src += [a, b]
            dst += [b, a]
            ln += [np.full(2 * len(a), res * math.hypot(di, dj))]
        self.src, self.dst, self.len = np.concatenate(src), np.concatenate(dst), np.concatenate(ln)


class ReactivePlanner:
    def __init__(self, p):
        self.p = p
        self._g = {}
        self.last_pts = None

    def path(self, grid, hint=None, visited=None):
        """Body-frame (base_link) path points from the car, or None. visited: body-frame points of
        track already driven; targets near them are avoided (never turn around onto old track)."""
        p = self.p
        clr = grid.dist.data[::2, ::2]
        nx, ny = clr.shape
        res = 2.0 * grid.res
        key = (nx, ny)
        if key not in self._g:
            self._g[key] = _Graph(nx, ny, res)
        g = self._g[key]
        cx = grid.x0 + (np.arange(nx) + 0.5) * res
        cy = grid.y0 + (np.arange(ny) + 0.5) * res
        X = np.repeat(cx, ny)
        Y = np.tile(cy, nx)
        flat = clr.ravel()
        free = (flat > p.react_free) & grid.visible_free(X, Y)
        i0 = int(np.clip(round((0.0 - cx[0]) / res), 0, nx - 1))
        j0 = int(np.clip(round((0.0 - cy[0]) / res), 0, ny - 1))
        start = i0 * ny + j0
        if not free[start]:
            cand = [(i, j) for i in range(i0 - 4, i0 + 5) for j in range(j0 - 4, j0 + 5)
                    if 0 <= i < nx and 0 <= j < ny and free[i * ny + j]]
            if not cand:
                return None
            i0, j0 = min(cand, key=lambda q: (q[0] - i0) ** 2 + (q[1] - j0) ** 2 - 0.5 * (q[0] - i0))
            start = i0 * ny + j0
        m = free[g.src] & free[g.dst]
        cmid = 0.5 * (flat[g.src[m]] + flat[g.dst[m]])
        w = g.len[m] * (1.0 + 2.5 * np.clip(1.2 - cmid, 0.0, 1.2))
        A = csr_matrix((w, (g.src[m], g.dst[m])), shape=(nx * ny, nx * ny))
        dist, pred = dijkstra(A, indices=start, return_predecessors=True)
        ok = np.isfinite(dist)
        if ok.sum() < 5:
            return None
        score = np.where(ok, dist, -1e9) - 6.0 * np.maximum(-X, 0.0) + 1.0 * np.minimum(flat, 1.0)
        if hint is not None:
            score = score + 1.5 * (X * math.cos(hint) + Y * math.sin(hint))
        if visited is not None and len(visited):
            from scipy.spatial import cKDTree
            dv, _ = cKDTree(visited).query(np.column_stack([X, Y]), distance_upper_bound=2.0)
            score = score - 30.0 * (dv < 2.0)
        tgt = int(np.argmax(score))
        chain = [tgt]
        while chain[-1] != start and pred[chain[-1]] >= 0 and len(chain) < 3000:
            chain.append(int(pred[chain[-1]]))
        chain = np.array(chain[::-1])
        pts = np.column_stack([cx[chain // ny], cy[chain % ny]])
        pts = np.vstack([[0.0, 0.0], pts])
        if len(pts) < 4:
            return None
        pts = np.column_stack([gaussian_filter1d(pts[:, c], 2.5, mode="nearest") for c in (0, 1)])
        pts[0] = 0.0
        seg = np.hypot(*np.diff(pts, axis=0).T)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        total = min(s[-1], p.react_len)
        if total < 1.0:
            return None
        sg = np.arange(0.0, total + 1e-6, 0.2)
        return np.column_stack([np.interp(sg, s, pts[:, 0]), np.interp(sg, s, pts[:, 1])])

    def reference(self, grid, v_max, hint=None, visited=None):
        pts = self.path(grid, hint, visited)
        if pts is None:
            return None
        p = self.p
        # extend a little backwards so the car (CoG ahead of base_link) projects inside the path
        back = np.column_stack([np.linspace(-1.0, -0.2, 5), np.zeros(5)])
        pts = np.vstack([back, pts])
        field = PathField(pts, False, grid.x0, grid.y0, grid.nx, grid.ny, grid.res, frame=grid.pose,
                          max_dist=4.0)
        th = field.psi
        kap_s = gaussian_filter1d(np.gradient(np.unwrap(th)) / 0.2, 2.0, mode="nearest")
        kap = np.abs(kap_s)
        v = np.minimum(v_max, np.sqrt(p.react_a_lat / np.maximum(kap, 1e-3)))
        # brake to the end of the visible path (it ends at a wall or the edge of what was seen)
        rem = field.s[-1] - field.s
        v = np.minimum(v, np.sqrt(2.0 * 4.0 * np.maximum(rem - 1.0, 0.0)) + 1.0)
        for i in range(len(v) - 2, -1, -1):
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2.0 * 4.0 * 0.2))
        v = np.maximum(v, 1.0)
        self.last_pts = pts
        return Reference(field, np.zeros(len(pts)), th, kap_s, v)
