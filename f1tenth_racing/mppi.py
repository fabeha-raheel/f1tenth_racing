"""MPPI over the references of the closed tracking loop, with the nonlinear dynamic single-track model.

Each sample is a smooth lateral-offset profile de(t) (m, from the raceline) and a speed-reduction
profile dv(t) <= 0, given as knots over the horizon. A rollout simulates the *closed loop*: the
same LQR steering and jerk-limited speed control that runs at 100 Hz on the car, driving the
nonlinear model (vehicle.Model: linear-tyre single track with load transfer, exact servos).

Cost: collision with the map or with live LiDAR returns (body circles), low clearance, slip angle
(spin warning), offsets / slowing (small), minus progress. The update is the importance-weighted
mean of the knot profiles. The result is smooth by construction (the car never sees sampling
noise), and with nothing in the way the best plan is "no offset": the car follows the raceline.
"""
import math
import time

import numpy as np

from .vehicle import Model


def wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class Reference:
    """A line to follow: PathField + per-index offset alpha, heading, curvature, planned speed."""

    def __init__(self, field, alpha, psi_r, kappa, vref):
        self.field = field
        self.alpha = alpha
        self.psi_r = psi_r
        self.kappa = kappa
        self.vref = vref
        self.N = field.N
        self.closed = field.closed
        self.length = field.length
        self.ds = max(field.length / max(field.N - (0 if field.closed else 1), 1), 1e-3)

    def psi_world(self, idx):
        fr = self.field.raster.frame
        return self.psi_r[idx] + (0.0 if fr is None else fr[2])


class Plan:
    """Offsets over time from t0: de(t), dv(t), linear between knots."""

    def __init__(self, t0, knots_t, de, dv):
        self.t0, self.kt, self.de, self.dv = t0, knots_t, de, dv

    def at(self, now):
        t = now - self.t0
        return float(np.interp(t, self.kt, self.de)), float(np.interp(t, self.kt, self.dv))


class MPPI:
    def __init__(self, p, tracker, seed=0):
        self.p = p
        self.veh = p.veh
        self.model = Model(p.veh)
        self.tr = tracker
        self.dt = p.roll_dt
        self.T = int(round(p.roll_horizon / self.dt))
        self.nk = p.n_knots
        self.kt = np.linspace(0.0, self.T * self.dt, self.nk)
        self.K = p.k_samples
        self.rng = np.random.default_rng(seed)
        self.last_ms = 0.0
        self.alive_frac = 1.0
        self.reset()

    def reset(self):
        self.de = np.zeros(self.nk)
        self.dv = np.zeros(self.nk)
        self.t_last = None

    def _shifted(self, now):
        if self.t_last is None:
            return self.de.copy(), self.dv.copy()
        t = self.kt + (now - self.t_last)
        return np.interp(t, self.kt, self.de), np.interp(t, self.kt, self.dv)

    def solve(self, x0, a0, ref, clear_fns, now, v_cap=None, u0=None):
        """x0: model state (x, y, yaw, v, beta, r, delta) floats; a0, u0: current accel / steering command.
        Returns a Plan."""
        t0 = time.perf_counter()
        p, veh, M, tr = self.p, self.veh, self.model, self.tr
        K, T, dt, nk = self.K, self.T, self.dt, self.nk
        de0, dv0 = self._shifted(now)
        rng = self.rng
        # ---- samples of knot profiles (smooth: random walk over knots)
        w = rng.standard_normal((K, nk))
        w[:, 0] *= 0.5
        de = de0[None, :] + p.sigma_de * np.cumsum(w, axis=1) / math.sqrt(nk)
        slow = rng.random(K) < p.slow_frac
        dvn = -np.abs(rng.standard_normal((K, nk))).cumsum(axis=1) * p.sigma_dv / math.sqrt(nk)
        dv = np.minimum(dv0[None, :] + np.where(slow[:, None], dvn, 0.3 * p.sigma_dv * rng.standard_normal((K, nk))), 0.0)
        de[0], dv[0] = de0, dv0                       # previous plan
        de[1], dv[1] = 0.0, 0.0                       # plain raceline
        de = np.clip(de, -p.de_max, p.de_max)
        # ---- per-step offsets (linear interpolation of the knots)
        ts = (np.arange(T) + 0.5) * dt
        fi = np.interp(ts, self.kt, np.arange(nk))
        i0 = np.minimum(fi.astype(int), nk - 2)
        f = fi - i0
        DE = de[:, i0] * (1 - f) + de[:, i0 + 1] * f      # (K, T)
        DV = dv[:, i0] * (1 - f) + dv[:, i0 + 1] * f

        x, y, yaw, v, beta, r, d = (np.full(K, float(q)) for q in x0)
        a_cmd = np.full(K, float(a0))
        u_prev = np.full(K, float(x0[6] if u0 is None else u0))
        cost = np.zeros(K)
        alive = np.ones(K, dtype=bool)
        prog = np.zeros(K)
        prog_dead = np.zeros(K)
        _, s_prev, _, _ = ref.field.lookup(np.array([x0[0]]), np.array([x0[1]]))
        s_prev = np.full(K, float(s_prev[0]))
        base = veh.body_dx - veh.lr
        offs = [base + c for c in p.circle_dx]
        lqr = tr.lqr_roll
        vcap = p.v_top if v_cap is None else min(v_cap, p.v_top)
        for t in range(T):
            err = tr.errors(ref, x, y, yaw, beta, v, DE[:, t], DV[:, t])
            ok = err["ok"]
            dsv = err["s"] - s_prev
            if ref.closed:
                dsv = (dsv + 0.5 * ref.length) % ref.length - 0.5 * ref.length
            dsv = np.where(ok & (np.abs(dsv) < 3.0), dsv, 0.0)
            prog += np.where(alive, dsv, 0.0)
            s_prev = err["s"]
            err["vref"] = np.minimum(err["vref"], vcap)
            a_cmd = tr.accel(err, v, a_cmd, dt)
            u_v = tr.speed_cmd(v, a_cmd, err["vref"] + 0.3)
            u_d = tr.steer(lqr, err, v, a_cmd, beta, r, d, u_prev)
            u_prev = u_d
            x, y, yaw, v, beta, r, d = M.step((x, y, yaw, v, beta, r, d), u_d, u_v, dt)
            cy_, sy_ = np.cos(yaw), np.sin(yaw)
            clr = np.full(K, 1e3)
            for off in offs:
                px, py = x + off * cy_, y + off * sy_
                for fn in clear_fns:
                    clr = np.minimum(clr, fn(px, py))
            clr = clr - p.car_radius
            hit = alive & ((clr < 0.0) | (np.abs(beta) > p.slip_spin) | ~ok)
            cost += np.where(hit, p.w_coll * (1.0 + (T - t) / T), 0.0)
            prog_dead = np.where(hit, prog, prog_dead)
            alive &= ~hit
            c = (p.w_clear * np.maximum(p.clear_soft - clr, 0.0) ** 2
                 + p.w_slip * np.maximum(np.abs(beta) - p.slip_ok, 0.0) ** 2
                 + p.w_err * err["e"] ** 2)
            cost += np.where(alive, c, 0.0)
        cost -= p.w_prog * np.where(alive, prog, prog_dead)
        cost += p.w_de * np.mean(de * de, axis=1) + p.w_dv * np.mean(dv * dv, axis=1)
        cost += p.w_dde * np.mean(np.diff(de, axis=1) ** 2, axis=1)
        S = cost - cost.min()
        lam = self._lambda(S, p.ess_frac)
        wgt = np.exp(-S / lam)
        wgt /= wgt.sum()
        self.de = wgt @ de
        self.dv = np.minimum(wgt @ dv, 0.0)
        self.t_last = now
        self.alive_frac = float(alive.mean())
        self.nominal_ok = bool(alive[1])
        el = time.perf_counter() - t0
        self.last_ms = 1000.0 * el
        if el > p.solve_budget:
            self.K = max(p.k_min, int(self.K * 0.9))
        elif el < 0.7 * p.solve_budget:
            self.K = min(p.k_max, int(self.K * 1.07) + 1)
        return Plan(now, self.kt.copy(), self.de.copy(), self.dv.copy())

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
