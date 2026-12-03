"""Map -> centerline + track widths -> minimum-curvature raceline, and the Track object used to race.

All of it is computed from what the car saw in this session (practice) and saved to
F1TENTH_DATA_DIR; nothing about any track is bundled with the package."""
import json
import os

import numpy as np
from scipy.ndimage import (binary_closing, binary_dilation, gaussian_filter1d, label,
                           minimum_filter1d)
from scipy.sparse import csr_matrix, diags, identity, vstack as sp_vstack
from scipy.sparse.linalg import splu

from .raster import PathField, Raster, esdf


# ---------------------------------------------------------------- geometry helpers
def resample_closed(P, ds):
    Q = np.vstack([P, P[:1]])
    d = np.hypot(*np.diff(Q, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(d)])
    n = max(int(round(s[-1] / ds)), 16)
    sg = np.linspace(0.0, s[-1], n, endpoint=False)
    return np.column_stack([np.interp(sg, s, Q[:, 0]), np.interp(sg, s, Q[:, 1])])


def smooth_closed(P, sigma_pts):
    return np.column_stack([gaussian_filter1d(P[:, c], sigma_pts, mode="wrap") for c in range(P.shape[1])])


def normals_closed(P):
    t = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    t /= np.hypot(t[:, 0], t[:, 1])[:, None] + 1e-9
    return t, np.column_stack([-t[:, 1], t[:, 0]])


def curvature_closed(P, span_m=1.0, smooth_m=1.0):
    """Signed curvature (left +) by circumscribed circle over ~span_m, then smoothed."""
    seg = np.hypot(*(np.roll(P, -1, 0) - P).T)
    ds = max(float(np.median(seg)), 1e-3)
    k = max(1, int(round(0.5 * span_m / ds)))
    a, b, c = np.roll(P, k, 0), P, np.roll(P, -k, 0)
    ab, bc, ac = b - a, c - b, c - a
    cross = ab[:, 0] * bc[:, 1] - ab[:, 1] * bc[:, 0]
    den = np.hypot(*ab.T) * np.hypot(*bc.T) * np.hypot(*ac.T) + 1e-9
    return gaussian_filter1d(2.0 * cross / den, max(smooth_m / ds, 0.5), mode="wrap"), seg


# ---------------------------------------------------------------- map -> free space
def free_space(hits, free, res, seed_xy, x0, y0):
    """Boolean drivable mask: observed free, not near a hit, connected to the driven path."""
    occ = (hits >= 2) & (hits.astype(np.float32) >= 0.2 * free.astype(np.float32))
    occ |= hits >= 6
    occ = binary_dilation(occ, iterations=1)
    fr = (free > 0) & ~occ
    fr = binary_closing(fr, iterations=2) & ~occ
    lab, _ = label(fr)
    ix = np.clip(((seed_xy[:, 0] - x0) / res).astype(int), 0, fr.shape[0] - 1)
    iy = np.clip(((seed_xy[:, 1] - y0) / res).astype(int), 0, fr.shape[1] - 1)
    ids = lab[ix, iy]
    ids = ids[ids > 0]
    if len(ids) == 0:
        return fr
    keep = np.bincount(ids).argmax()
    return lab == keep


def ray_widths(free_r, P, n, max_w=8.0, step=None):
    """Distance from each point along +n (left) and -n (right) to the first non-free cell."""
    step = step or 0.5 * free_r.res
    rr = np.arange(step, max_w, step)
    out = []
    for sgn in (1.0, -1.0):
        X = P[:, 0:1] + sgn * rr[None, :] * n[:, 0:1]
        Y = P[:, 1:2] + sgn * rr[None, :] * n[:, 1:2]
        ok = free_r.sample(X, Y).astype(bool)
        first_bad = np.where(ok.all(axis=1), len(rr) - 1, np.argmin(ok, axis=1))
        out.append(rr[first_bad])
    return out[0], out[1]


def extract_centerline(free_r, loop_xy, ds):
    """Driven loop -> centerline by repeatedly moving each point to the middle between the walls
    measured along its normal on the map. Returns (C, w_left, w_right)."""
    C = smooth_closed(resample_closed(loop_xy, ds), 1.0 / ds)
    for it in range(5):
        t, n = normals_closed(C)
        wl, wr = ray_widths(free_r, C, n)
        shift = np.clip(0.5 * (wl - wr), -1.5, 1.5)
        shift = gaussian_filter1d(shift, 0.5 / ds, mode="wrap")
        C = C + shift[:, None] * n
        C = smooth_closed(resample_closed(C, ds), (1.0 if it < 4 else 0.6) / ds)
    t, n = normals_closed(C)
    wl, wr = ray_widths(free_r, C, n)
    k = max(1, int(round(0.6 / ds)))
    wl = minimum_filter1d(wl, 2 * k + 1, mode="wrap")
    wr = minimum_filter1d(wr, 2 * k + 1, mode="wrap")
    return C, wl, wr


# ---------------------------------------------------------------- raceline
def min_curvature_offsets(C, wl, wr, p):
    """Offsets alpha along the centerline normals that minimise sum |second difference|^2 (+ a small
    length term), inside the walls minus a margin. Bounded linear least squares (scipy lsq_linear)."""
    N = len(C)
    w = wl + wr
    margin = np.full(N, p.wall_margin)
    margin = np.maximum(np.minimum(margin, 0.5 * w - 0.05), min(p.wall_margin_tight, p.wall_margin))
    hi = wl - margin
    lo = -(wr - margin)
    bad = hi <= lo
    mid = 0.5 * (wl - wr)
    hi = np.where(bad, mid + 1e-3, hi)
    lo = np.where(bad, mid - 1e-3, lo)

    _, n = normals_closed(C)
    D2 = _cyclic(N, [1.0, -2.0, 1.0], [-1, 0, 1])
    D1 = _cyclic(N, [-1.0, 1.0], [0, 1])
    lw = np.sqrt(p.raceline_len_weight)
    A = sp_vstack([D2 @ diags(n[:, 0]), D2 @ diags(n[:, 1]),
                   lw * (D1 @ diags(n[:, 0])), lw * (D1 @ diags(n[:, 1]))]).tocsc()
    b = -np.concatenate([D2 @ C[:, 0], D2 @ C[:, 1], lw * (D1 @ C[:, 0]), lw * (D1 @ C[:, 1])])
    alpha = box_qp(A, b, lo, hi)
    return alpha, lo, hi


def _cyclic(N, vals, offs):
    rows, cols, data = [], [], []
    for v, o in zip(vals, offs):
        rows.append(np.arange(N))
        cols.append((np.arange(N) + o) % N)
        data.append(np.full(N, v))
    return csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(N, N))


def box_qp(A, b, lo, hi, iters=3000, tol=1e-6):
    """min |A x - b|^2  s.t. lo <= x <= hi, by ADMM with one sparse LU factorisation."""
    H = (A.T @ A).tocsc()
    g = A.T @ b
    N = H.shape[0]
    rho = max(float(H.diagonal().mean()), 1e-6)
    lu = splu((H + rho * identity(N, format="csc")).tocsc())
    z = np.clip(np.zeros(N), lo, hi)
    u = np.zeros(N)
    for it in range(iters):
        x = lu.solve(g + rho * (z - u))
        z_old = z
        z = np.clip(x + u, lo, hi)
        u = u + x - z
        if it % 25 == 0 and np.max(np.abs(x - z)) < tol and np.max(np.abs(z - z_old)) < tol:
            break
    return z


# ---------------------------------------------------------------- the track used to drive
class Track:
    """Centerline (index i) with widths and raceline offset; static map distance field; index field.

    Everything MPPI needs per rollout point is a raster lookup:
      field.lookup(x, y) -> centerline index i, s, lateral offset e
      alpha[i] raceline offset, psi_r[i] raceline heading, vref[i] planned speed, race_xy[i]."""

    def __init__(self, C, wl, wr, alpha, free_mask, x0, y0, res, p):
        self.p = p
        self.C = np.asarray(C, float)
        self.wl = np.asarray(wl, float)
        self.wr = np.asarray(wr, float)
        self.alpha = np.asarray(alpha, float)
        self.free_mask = free_mask.astype(bool)
        self.x0, self.y0, self.res = float(x0), float(y0), float(res)
        nx, ny = self.free_mask.shape
        self.static = Raster(esdf(self.free_mask, res, p.esdf_cap).astype(np.float32), x0, y0, res, fill=0.0)
        self.freeR = Raster(self.free_mask, x0, y0, res, fill=False)
        self.field = PathField(self.C, True, x0, y0, nx, ny, res,
                               max_dist=float(np.max(np.maximum(wl, wr))) + 1.5)
        _, n = normals_closed(self.C)
        self.race_xy = self.C + self.alpha[:, None] * n
        kap, seg = curvature_closed(self.race_xy, 1.0, 0.8)
        self.kappa = kap
        self.race_ds = np.maximum(seg, 1e-3)
        t = np.roll(self.race_xy, -1, 0) - np.roll(self.race_xy, 1, 0)
        self.psi_r = np.arctan2(t[:, 1], t[:, 0])
        self.length = self.field.length
        self.race_length = float(self.race_ds.sum())
        self.vref = np.full(len(self.C), 3.0)

    # ------------------------------------------------------------ persistence
    def save(self, folder, extra=None):
        os.makedirs(folder, exist_ok=True)
        tmp = os.path.join(folder, "track.npz.tmp.npz")
        np.savez_compressed(tmp, C=self.C, wl=self.wl, wr=self.wr, alpha=self.alpha,
                            free=np.packbits(self.free_mask, axis=None), shape=np.array(self.free_mask.shape),
                            geo=np.array([self.x0, self.y0, self.res]))
        os.replace(tmp, os.path.join(folder, "track.npz"))
        # human-readable copies
        _, n = normals_closed(self.C)
        _atomic_txt(os.path.join(folder, "centerline.csv"), np.column_stack([self.C, self.wr, self.wl]),
                    "x_m,y_m,w_tr_right_m,w_tr_left_m")
        _atomic_txt(os.path.join(folder, "raceline.csv"),
                    np.column_stack([self.race_xy, self.vref, self.kappa]), "x_m,y_m,v_mps,kappa_radpm")
        _write_pgm(os.path.join(folder, "map.pgm"), self.free_mask)
        tmp = os.path.join(folder, "map.yaml.tmp")
        with open(tmp, "w") as f:
            f.write(f"image: map.pgm\nresolution: {self.res}\norigin: [{self.x0}, {self.y0}, 0.0]\n"
                    "negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n")
        os.replace(tmp, os.path.join(folder, "map.yaml"))
        if extra:
            save_json(os.path.join(folder, "track_info.json"), extra)

    @staticmethod
    def load(folder, p):
        path = os.path.join(folder, "track.npz")
        if not os.path.isfile(path):
            return None
        z = np.load(path)
        shape = tuple(int(v) for v in z["shape"])
        free = np.unpackbits(z["free"])[: shape[0] * shape[1]].reshape(shape).astype(bool)
        x0, y0, res = (float(v) for v in z["geo"])
        C, wl, wr, alpha = z["C"], z["wl"], z["wr"], z["alpha"]
        if len(C) < 30 or not np.all(np.isfinite(C)) or not np.all(np.isfinite(alpha)):
            return None
        return Track(C, wl, wr, alpha, free, x0, y0, res, p)


def build_track(gmap, loop_xy, p, log=print):
    """Global map + driven loop -> Track (centerline, widths, raceline offsets)."""
    cr = gmap.crop()
    if cr is None:
        return None
    hits, free, x0, y0 = cr
    res = gmap.res
    mask = free_space(hits, free, res, loop_xy, x0, y0)
    free_r = Raster(mask, x0, y0, res, fill=False)
    C, wl, wr = extract_centerline(free_r, loop_xy, p.center_ds)
    alpha, lo, hi = min_curvature_offsets(C, wl, wr, p)
    tr = Track(C, wl, wr, alpha, mask, x0, y0, res, p)
    log(f"track: {tr.length:.1f} m centerline, width {np.median(wl + wr):.2f} m "
        f"(min {np.min(wl + wr):.2f}), raceline {tr.race_length:.1f} m")
    return tr


# ---------------------------------------------------------------- small file helpers
def _atomic_txt(path, arr, header):
    tmp = path + ".tmp"
    np.savetxt(tmp, arr, delimiter=",", fmt="%.4f", header=header)
    os.replace(tmp, path)


def save_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _write_pgm(path, mask):
    img = np.where(mask, 254, 0).astype(np.uint8).T[::-1]     # row 0 = top (max y)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(f"P5\n{img.shape[1]} {img.shape[0]}\n255\n".encode())
        f.write(img.tobytes())
    os.replace(tmp, path)
