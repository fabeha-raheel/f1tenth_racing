"""LiDAR-only reference path ("ridge" through the free space) and a last-resort fallback."""
import math

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

_CANDS = np.linspace(-0.40, 0.40, 17)
_RR = np.arange(0.3, 4.01, 0.25)
_MIN_RAY = 0.5          # the first two ray samples (0.3 m, 0.55 m) must be free to take a step


class _GeoGraph:
    """8-connected graph over a 2x-coarsened copy of the local costmap (built once, reused)."""

    def __init__(self, nx, ny, res):
        self.nx, self.ny, self.res = nx, ny, res
        ii, jj = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        src, dst, ln = [], [], []
        for di, dj in ((1, 0), (0, 1), (1, 1), (1, -1)):
            m = (ii + di < nx) & (jj + dj >= 0) & (jj + dj < ny)
            a = (ii[m] * ny + jj[m])
            b = ((ii[m] + di) * ny + jj[m] + dj)
            src += [a, b]
            dst += [b, a]
            ln += [np.full(2 * len(a), res * np.hypot(di, dj))]
        self.src, self.dst, self.len = np.concatenate(src), np.concatenate(dst), np.concatenate(ln)


_GEO = {}


def _visible(grid, x, y):
    """Cells the LiDAR actually saw as free (in the field of view, in front of the beam's hit).
    Keeps the path from leaking between sparse far beams or into space behind a wall."""
    if grid.scan is None:
        return np.ones(len(x), dtype=bool)
    r, ang, rmax = grid.scan
    r = np.where(np.isfinite(r) & (r > 0.03), np.minimum(r, rmax), rmax)
    a = np.arctan2(y, x)
    d = np.hypot(x, y)
    k = np.clip(np.searchsorted(ang, a), 1, len(ang) - 1)
    rb = np.minimum(r[k], r[k - 1])
    fov = (a >= ang[0]) & (a <= ang[-1])
    return (fov & (d <= rb - 0.1)) | (d < 0.5)


def geo_path(grid, p, hint=None):
    """Shortest clearance-weighted path through the free space to the reachable cell that is farthest
    along it. Unlike a greedy walk, it turns into a 90-degree corner instead of running into the
    outer wall. Returns body-frame points (M,2) from the car, or None."""
    clr = grid.esdf[::2, ::2]
    nx, ny = clr.shape
    res = 2.0 * grid.res
    key = (nx, ny, res)
    if key not in _GEO:
        _GEO[key] = _GeoGraph(nx, ny, res)
    g = _GEO[key]
    flat = clr.ravel()
    free = flat > p.ridge_free
    x0, y0 = grid.x0 + 0.5 * res, grid.y0 + 0.5 * res
    cx, cy = x0 + np.arange(nx) * res, y0 + np.arange(ny) * res
    free &= _visible(grid, np.repeat(cx, ny), np.tile(cy, nx))
    i0, j0 = int(round((0.0 - x0) / res)), int(round((0.0 - y0) / res))
    start = i0 * ny + j0
    if not free[start]:                       # car close to a wall: start from the best cell nearby
        win = [(i, j) for i in range(i0 - 3, i0 + 4) for j in range(j0 - 3, j0 + 4)
               if 0 <= i < nx and 0 <= j < ny and free[i * ny + j]]
        if not win:
            return None
        i0, j0 = min(win, key=lambda q: (q[0] - i0) ** 2 + (q[1] - j0) ** 2 - 0.5 * (q[0] - i0))
        start = i0 * ny + j0
    m = free[g.src] & free[g.dst]
    # stay near the middle: up to 3x cost when close to a wall
    w = g.len[m] * (1.0 + 2.0 * np.clip(1.0 - 0.5 * (flat[g.src[m]] + flat[g.dst[m]]), 0.0, 1.0))
    A = csr_matrix((w, (g.src[m], g.dst[m])), shape=(nx * ny, nx * ny))
    dist, pred = dijkstra(A, indices=start, return_predecessors=True)
    ok = np.isfinite(dist)
    if ok.sum() < 5:
        return None
    X = np.repeat(cx, ny)
    # farthest reachable cell, not behind the car, not hugging a wall
    score = np.where(ok, dist, -1e9) - 5.0 * np.maximum(-X, 0.0) + 1.0 * np.minimum(flat, 0.8)
    if hint is not None:                      # rejoining: prefer the direction the saved line goes
        score = score + 1.5 * (X * math.cos(hint) + np.tile(cy, nx) * math.sin(hint))
    tgt = int(np.argmax(score))
    path = [tgt]
    while path[-1] != start and pred[path[-1]] >= 0 and len(path) < 2000:
        path.append(int(pred[path[-1]]))
    path = path[::-1]
    pts = np.column_stack([cx[np.array(path) // ny], cy[np.array(path) % ny]])
    pts = np.vstack([[0.0, 0.0], pts])
    if len(pts) < 3:
        return None
    pts = np.column_stack([gaussian_filter1d(pts[:, c], 2.5, mode="nearest") for c in (0, 1)])
    pts[0] = 0.0
    return pts


def ridge_path(grid, p, v_cap, hint=None):
    """Reference through the LiDAR free space: geodesic path (geo_path), else a greedy ridge walk.
    hint: optional body-frame heading (rad) the path should prefer (direction of the saved line)."""
    try:
        pts = geo_path(grid, p, hint)
    except Exception:
        pts = None
    if pts is None:
        return greedy_ridge_path(grid, p, v_cap)
    seg = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = min(s[-1], p.ridge_n * p.ridge_step)
    if total < 2 * p.ridge_step:
        return greedy_ridge_path(grid, p, v_cap)
    sg = np.arange(0.0, total + 1e-6, p.ridge_step)
    X, Y = np.interp(sg, s, pts[:, 0]), np.interp(sg, s, pts[:, 1])
    TH = np.arctan2(np.diff(Y), np.diff(X))
    TH = np.append(TH, TH[-1])
    return _finish(grid, p, v_cap, X, Y, np.unwrap(TH))


def greedy_ridge_path(grid, p, v_cap):
    """Greedy walk along the ridge of the distance field. Returns ref (N,5): x, y, v, s, theta
    in the body frame."""
    n, step = p.ridge_n, p.ridge_step
    x = y = th = 0.0
    X, Y, TH = [0.0], [0.0], [0.0]
    for _ in range(n):
        thc = th + _CANDS
        nx = x + step * np.cos(thc)
        ny = y + step * np.sin(thc)
        clr = np.minimum(grid.clearance(nx, ny), 1.5)
        rx = x + _RR[None, :] * np.cos(thc)[:, None]
        ry = y + _RR[None, :] * np.sin(thc)[:, None]
        free = grid.clearance(rx, ry) > p.ridge_free
        ray = np.cumprod(free, axis=1).sum(axis=1) * 0.25
        score = clr + 0.5 * ray - 0.5 * np.abs(_CANDS) - 0.15 * np.abs(thc)
        # never step through a wall: the LiDAR sees walls as thin lines, so the distance field rises
        # again behind them and the greedy walk used to cross into a corner's outer wall
        ok = ray >= _MIN_RAY
        if not ok.any():
            break
        score = np.where(ok, score, -np.inf)
        k = int(np.argmax(score))
        th, x, y = float(thc[k]), float(nx[k]), float(ny[k])
        X.append(x)
        Y.append(y)
        TH.append(th)
    if len(X) < 3:                      # blocked right in front: short stub, the speed profile brakes
        for _ in range(3 - len(X)):
            X.append(X[-1] + 0.1 * math.cos(TH[-1]))
            Y.append(Y[-1] + 0.1 * math.sin(TH[-1]))
            TH.append(TH[-1])
    X, Y, TH = np.array(X), np.array(Y), np.array(TH)
    theta = np.append(TH[1:], TH[-1])
    return _finish(grid, p, v_cap, X, Y, theta)


def _finish(grid, p, v_cap, X, Y, theta):
    """Speed profile (lateral accel + braking to the end) and (N,5) ref rows."""
    step = p.ridge_step
    kap = np.abs(np.diff(theta)) / np.maximum(np.hypot(np.diff(X), np.diff(Y)), 0.1)
    kap = np.append(kap, kap[-1])
    kap = np.convolve(np.pad(kap, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    v = np.minimum(v_cap, np.sqrt(p.a_lat_react / np.maximum(kap, 1e-3)))
    clr_end = float(grid.clearance(np.array([X[-1]]), np.array([Y[-1]]))[0])
    v[-1] = min(v[-1], v_cap * float(np.clip((clr_end - 0.2) / 1.0, 0.3, 1.0)))
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2.0 * p.prof_a_dec * step))
    v = np.maximum(v, 0.8)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(X), np.diff(Y)))])
    return np.column_stack([X, Y, v, s, theta])


def gap_fallback(ranges, angles, range_max):
    """Used only if the planner raises: steer to the farthest beam, slowly."""
    r = np.nan_to_num(ranges, nan=0.0, posinf=range_max)
    front = np.abs(angles) < math.radians(90)
    if not front.any():
        return 0.0, 1.0
    target = angles[front][int(np.argmax(r[front]))]
    return float(np.clip(target, -0.4, 0.4)), 1.0
