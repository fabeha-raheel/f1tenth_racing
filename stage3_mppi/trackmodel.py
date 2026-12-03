"""Turn the lap recorded in practice into a raceline + speed profile, and serve it to MPPI."""
import json
import os

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter


# ---------------------------------------------------------------- file helpers
def save_atomic(path, arr, fmt="%.3f"):
    tmp = path + ".tmp"
    np.savetxt(tmp, arr, delimiter=",", fmt=fmt)
    os.replace(tmp, path)


def save_json_atomic(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def load_line(path):
    """N x 3 array (x, y, v) or None. Never raises."""
    if not path or not os.path.isfile(path):
        return None
    try:
        line = np.loadtxt(path, delimiter=",", ndmin=2)
        if line.shape[1] < 3 or len(line) < 20 or not np.all(np.isfinite(line)):
            return None
        return line[:, :3]
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------- building
def _resample_closed(arr, ds):
    pc = np.vstack([arr, arr[:1]])
    d = np.hypot(*np.diff(pc[:, :2], axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(d)])
    total = s[-1]
    n = max(int(round(total / ds)), 8)
    sg = np.linspace(0.0, total, n, endpoint=False)
    return np.column_stack([np.interp(sg, s, pc[:, c]) for c in range(arr.shape[1])])


def _speed_profile(Q, p):
    n = len(Q)
    nxt, prv = np.roll(Q, -1, 0), np.roll(Q, 1, 0)
    ab, bc, ac = Q - prv, nxt - Q, nxt - prv
    cross = ab[:, 0] * bc[:, 1] - ab[:, 1] * bc[:, 0]
    den = np.hypot(*ab.T) * np.hypot(*bc.T) * np.hypot(*ac.T) + 1e-9
    kap = gaussian_filter1d(2.0 * np.abs(cross) / den, 2.0, mode="wrap")
    vlim = np.minimum(p.v_max_legacy, np.sqrt(p.a_lat / np.maximum(kap, 1e-3)))
    seg = np.hypot(*(nxt - Q).T)
    v = np.tile(vlim, 3)
    dd = np.tile(seg, 3)
    for i in range(len(v) - 1):
        v[i + 1] = min(v[i + 1], np.sqrt(v[i] ** 2 + 2.0 * p.prof_a_acc * dd[i]))
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2.0 * p.prof_a_dec * dd[i]))
    return np.maximum(v[n:2 * n], 1.0)


def build_line(rec, p, optimize):
    """rec: rows (x, y, yaw, free_left, free_right) of one lap, finish line to finish line.
    Returns N x 3 (x, y, v) or None."""
    rec = np.asarray(rec, dtype=float)
    if rec.ndim != 2 or len(rec) < 20:
        return None
    keep = np.r_[True, np.hypot(*np.diff(rec[:, :2], axis=0).T) > 1e-3]
    rec = rec[keep]
    if len(rec) < 20:
        return None
    R = _resample_closed(rec[:, [0, 1, 3, 4]], p.line_ds)
    P = np.column_stack([gaussian_filter1d(R[:, c], p.line_smooth_sigma, mode="wrap") for c in (0, 1)])
    dl = gaussian_filter1d(median_filter(R[:, 2], size=7, mode="wrap"), 2.0, mode="wrap")
    dr = gaussian_filter1d(median_filter(R[:, 3], size=7, mode="wrap"), 2.0, mode="wrap")

    Q = P
    if optimize:
        t = np.roll(P, -1, 0) - np.roll(P, 1, 0)
        t /= np.hypot(*t.T)[:, None] + 1e-9
        nrm = np.column_stack([-t[:, 1], t[:, 0]])
        hi = np.clip(dl - p.line_margin, 0.0, p.line_max_off)
        lo = -np.clip(dr - p.line_margin, 0.0, p.line_max_off)
        a = np.zeros(len(P))
        for _ in range(p.line_iters):
            mid = 0.5 * (np.roll(Q, 1, 0) + np.roll(Q, -1, 0))
            a_new = np.sum((mid - P) * nrm, axis=1)
            a = np.clip(a + 1.6 * (a_new - a), lo, hi)
            Q = P + a[:, None] * nrm
        Q = np.column_stack([gaussian_filter1d(Q[:, c], 1.5, mode="wrap") for c in (0, 1)])
    v = _speed_profile(Q, p)
    return np.column_stack([Q, v])


# ---------------------------------------------------------------- following
class LineRef:
    """Serves the next part of a closed line as an MPPI reference in the body frame."""

    def __init__(self, line, p):
        self.p = p
        self.xy = np.asarray(line[:, :2], dtype=float)
        self.v = np.asarray(line[:, 2], dtype=float)
        self.n = len(line)
        self.last = None

    def locate(self, x, y):
        if self.last is not None:
            idx = (self.last + np.arange(-10, 40)) % self.n
            d2 = (self.xy[idx, 0] - x) ** 2 + (self.xy[idx, 1] - y) ** 2
            k = int(np.argmin(d2))
            if d2[k] < 2.5 ** 2:
                self.last = int(idx[k])
                return self.last, float(np.sqrt(d2[k]))
        d2 = (self.xy[:, 0] - x) ** 2 + (self.xy[:, 1] - y) ** 2
        k = int(np.argmin(d2))
        self.last = k
        return k, float(np.sqrt(d2[k]))

    def reference(self, x, y, yaw, scale, v=None):
        """v: optional speed array (one per waypoint) used instead of the stored CSV speeds."""
        i, dist = self.locate(x, y)
        if dist > self.p.line_lost_dist:
            return None
        idx = (i + self.p.ref_stride * np.arange(self.p.ref_points)) % self.n
        dx, dy = self.xy[idx, 0] - x, self.xy[idx, 1] - y
        c, s = np.cos(yaw), np.sin(yaw)
        bx, by = c * dx + s * dy, -s * dx + c * dy
        dbx, dby = np.diff(bx), np.diff(by)
        sarr = np.concatenate([[0.0], np.cumsum(np.hypot(dbx, dby))])
        th = np.arctan2(dby, dbx)
        th = np.append(th, th[-1])
        vel = self.v if v is None else v
        return np.column_stack([bx, by, vel[idx] * scale, sarr, th])
