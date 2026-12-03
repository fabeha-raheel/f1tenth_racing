"""MPPI on the nonlinear dynamic single-track model (vehicle.Model), fully vectorised with numpy.

Samples:
  * open-loop: warm-started control sequence + temporally correlated noise
  * closed-loop: a pure-pursuit / speed-profile policy on the reference + the same kind of noise
    (keeps many samples near the raceline at high speed, where open-loop noise is mostly wasted)
The update is the importance-weighted mean of the controls the samples actually applied.

Cost per step: offset from the raceline, heading, speed vs the planned speed (over-speed weighs
more), wall/obstacle clearance from the map and the live LiDAR, slip angle (spin warning), steering
rate; minus progress along the track at the end. Hitting something ends the sample's progress.
"""
import math
import time

import numpy as np

from .speed import DecelTable
from .vehicle import Model


def wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class Reference:
    """What MPPI follows: a PathField plus per-index raceline offset, heading, speed."""

    def __init__(self, field, alpha, psi_r, vref, target_xy):
        self.field = field
        self.alpha = alpha
        self.psi_r = psi_r
        self.vref = vref
        self.target_xy = target_xy           # world points of the line to follow (pure pursuit)
        self.N = field.N
        self.closed = field.closed
        self.length = field.length
        self.ds = max(field.length / max(field.N - (0 if field.closed else 1), 1), 1e-3)

    def target_world(self, idx):
        """target_xy is in the field's frame; return world coordinates."""
        P = self.target_xy[idx]
        fr = self.field.raster.frame
        if fr is None:
            return P[..., 0], P[..., 1]
        c, s = math.cos(fr[2]), math.sin(fr[2])
        return fr[0] + c * P[..., 0] - s * P[..., 1], fr[1] + s * P[..., 0] + c * P[..., 1]

    def psi_world(self, idx):
        fr = self.field.raster.frame
        return self.psi_r[idx] + (0.0 if fr is None else fr[2])


class MPPI:
    def __init__(self, p, seed=0):
        self.p = p
        self.veh = p.veh
        self.model = Model(p.veh)
        self.T = p.horizon
        self.dt = p.dt
        self.K = p.k_samples
        self.rng = np.random.default_rng(seed)
        self.last_ms = 0.0
        self.last_cost = 0.0
        dec = DecelTable(p.veh, p.brake_growth, p.veh.a_max)
        self.dec_v, self.dec_a = dec.v, dec.a
        self.reset()

    def min_speed_cmd(self, v):
        """Lowest speed command whose servo braking keeps the car directionally stable."""
        return v - np.interp(v, self.dec_v, self.dec_a) / self.model.kp_brk

    def reset(self):
        self.U = np.zeros((self.T, 2))
        self.U[:, 1] = 1.0
        self.t_last = None

    def _shift(self, now):
        if self.t_last is None:
            return
        k = min(max((now - self.t_last) / self.dt, 0.0), self.T - 1.0)
        base = np.arange(self.T, dtype=float)
        for c in range(2):
            self.U[:, c] = np.interp(base + k, base, self.U[:, c])

    def _noise(self, K, v0):
        p = self.p
        rho = p.noise_rho
        w = self.rng.standard_normal((self.T, K, 2))
        eps = np.empty_like(w)
        eps[0] = w[0]
        a = math.sqrt(1.0 - rho * rho)
        for t in range(1, self.T):
            eps[t] = rho * eps[t - 1] + a * w[t]
        scale = self.rng.choice([0.4, 1.0, 2.0], size=K, p=[0.35, 0.45, 0.2])
        eps *= scale[None, :, None]
        eps[:, :, 0] *= p.sigma_steer * min(1.0, max(p.steer_noise_v / max(v0, 0.1), 0.2))
        eps[:, :, 1] *= p.sigma_v
        eps[:, :2] = 0.0                     # sample 0: nominal, sample 1: pure policy
        return eps

    @staticmethod
    def _lambda(Sc, frac):
        target = max(8.0, frac * len(Sc))
        lo, hi = 1e-3, max(float(Sc.max()), 1.0) * 10.0
        for _ in range(18):
            mid = math.sqrt(lo * hi)
            w = np.exp(-Sc / mid)
            ess = w.sum() ** 2 / (np.sum(w * w) + 1e-30)
            if ess < target:
                lo = mid
            else:
                hi = mid
        return math.sqrt(lo * hi)

    # ------------------------------------------------------------------ main
    def solve(self, x0, ref, clear_fns, now, v_cap=None):
        """x0: model state tuple of floats. clear_fns: callables (x, y) -> clearance (m).
        Returns (steer_cmd, speed_cmd, info)."""
        t0 = time.perf_counter()
        p, veh, M = self.p, self.veh, self.model
        self._shift(now)
        K, T, dt = self.K, self.T, self.dt
        v_top = p.v_top if v_cap is None else min(p.v_top, v_cap)
        eps = self._noise(K, float(x0[3]))
        n_pol = int(p.policy_frac * K)
        is_pol = np.zeros(K, dtype=bool)
        is_pol[1] = True
        is_pol[K - n_pol:] = True

        x, y, yaw, v, beta, r, d = (np.full(K, float(q)) for q in x0)
        state = (x, y, yaw, v, beta, r, d)
        cost = np.zeros(K)
        alive = np.ones(K, dtype=bool)
        prog = np.zeros(K)
        prog_dead = np.zeros(K)
        idx0, s0, _, _ = ref.field.lookup(np.array([x0[0]]), np.array([x0[1]]))
        s_prev = np.full(K, float(s0[0]))
        u_hist = np.empty((T, K, 2))
        d_prev = np.full(K, float(x0[6]))
        ca = self._circles()
        L = veh.L
        la0, la1 = p.pp_lookahead
        lost = np.zeros(K)

        for t in range(T):
            x, y, yaw, v, beta, r, d = state
            idx, s, e, ok = ref.field.lookup(x, y)
            # ---- progress along the line (wrap on a closed track)
            dsv = s - s_prev
            if ref.closed:
                dsv = (dsv + 0.5 * ref.length) % ref.length - 0.5 * ref.length
            dsv = np.where(ok & (np.abs(dsv) < 3.0), dsv, 0.0)
            prog += np.where(alive, dsv, 0.0)
            s_prev = s
            lost += ~ok
            # ---- policy (pure pursuit on the raceline + profile speed)
            ld = la0 + la1 * v
            k_ahead = np.minimum((ld / ref.ds).astype(np.int64), ref.N - 1)
            j = (idx + k_ahead) % ref.N if ref.closed else np.minimum(idx + k_ahead, ref.N - 1)
            tx, ty = ref.target_world(j)
            eta = wrap(np.arctan2(ty - y, tx - x) - yaw - beta)
            k_pp = 2.0 * np.sin(eta) / np.maximum(ld, 0.3)          # curvature to the lookahead point
            d_pol = np.arctan(L * k_pp) + veh.k_us * v * v * k_pp     # + understeer of the dynamic model
            jv = (idx + np.minimum((0.25 * v / ref.ds).astype(np.int64), ref.N - 1))
            jv = jv % ref.N if ref.closed else np.minimum(jv, ref.N - 1)
            v_pol = ref.vref[jv]
            u_d = np.where(is_pol, d_pol, self.U[t, 0]) + eps[t, :, 0]
            u_v = np.where(is_pol, v_pol, self.U[t, 1]) + eps[t, :, 1]
            u_d = np.clip(u_d, -veh.s_max, veh.s_max)
            u_v = np.clip(np.maximum(u_v, self.min_speed_cmd(v)), 0.0, v_top)
            u_hist[t, :, 0] = u_d
            u_hist[t, :, 1] = u_v

            # ---- stage cost at the current state
            e_ref = ref.alpha[idx]
            vr = np.minimum(ref.vref[idx], v_top)
            head = wrap(yaw + beta - ref.psi_world(idx))
            c = p.w_line * (e - e_ref) ** 2 + p.w_head * head * head
            dv = v - vr
            c += np.where(dv > 0.0, p.w_v_over * dv * dv, p.w_v_under * dv * dv)
            c += p.w_slip * np.maximum(np.abs(beta) - p.slip_ok, 0.0) ** 2
            c += p.w_dsteer * (u_d - d_prev) ** 2
            d_prev = u_d
            cost += np.where(alive, c, 0.0)

            # ---- step the model
            state = M.step(state, u_d, u_v, dt)
            x, y, yaw, v, beta, r, d = state
            # ---- collision / clearance at the new state (body circles)
            cy_, sy_ = np.cos(yaw), np.sin(yaw)
            clr = np.full(K, 1e3)
            for off in ca:
                px, py = x + off * cy_, y + off * sy_
                for fn in clear_fns:
                    clr = np.minimum(clr, fn(px, py))
            clr = clr - p.car_radius
            spin = np.abs(beta) > 1.0
            hit = alive & ((clr < 0.0) | spin)
            cost += np.where(hit, p.w_coll * (1.0 + (T - t) / T), 0.0)
            prog_dead = np.where(hit, prog, prog_dead)
            alive &= ~hit
            cost += np.where(alive, p.w_clear * np.maximum(p.clear_soft - clr, 0.0) ** 2, 0.0)

        final_prog = np.where(alive, prog, prog_dead)
        cost -= p.w_prog * final_prog
        cost += 5.0 * lost
        S = cost - cost.min()
        lam = self._lambda(S, p.ess_frac)
        w = np.exp(-S / lam)
        w /= w.sum()
        U = np.einsum("k,tkc->tc", w, u_hist)
        # light smoothing of the steering sequence
        pad = np.pad(U[:, 0], 1, mode="edge")
        U[:, 0] = np.convolve(pad, [0.2, 0.6, 0.2], mode="valid")
        self.U = U
        self.t_last = now
        best = int(np.argmin(cost))
        self.best_traj_cost = float(cost[best])
        self.alive_frac = float(alive.mean())
        el = time.perf_counter() - t0
        self.last_ms = 1000.0 * el
        if el > p.solve_budget:
            self.K = max(p.k_min, int(self.K * 0.9))
        elif el < 0.7 * p.solve_budget:
            self.K = min(p.k_max, int(self.K * 1.07) + 1)
        return float(U[0, 0]), float(U[0, 1])

    def _circles(self):
        """Circle centres relative to the CoG along the heading."""
        base = self.veh.body_dx - self.veh.lr
        return [base + c for c in self.p.circle_dx]
