"""Vectorised (numpy) MPPI for a kinematic bicycle with steering slew and speed-command lag."""
import time

import numpy as np


def wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class MPPI:
    def __init__(self, p, seed=1):
        self.p = p
        self.T = p.horizon_steps
        self.dt = p.dt
        self.K = p.k_init
        self.rng = np.random.default_rng(seed)
        self.sig = np.array([p.sigma_steer, p.sigma_v])
        self.reset()

    def reset(self):
        self.U = np.zeros((self.T, 2))
        self.U[:, 1] = 1.0
        self.t_last = None
        self.last_ms = 0.0
        self._rad = self.p.car_radius

    # ------------------------------------------------------------------ helpers
    def _shift(self, now):
        if self.t_last is None:
            return
        shift = min(max((now - self.t_last) / self.dt, 0.0), 3.0)
        base = np.arange(self.T)
        idx = base + shift
        for c in range(2):
            self.U[:, c] = np.interp(idx, base, self.U[:, c])

    def _noise(self, K, v0=0.0):
        white = self.rng.standard_normal((K, self.T, 2))
        eps = np.empty_like(white)
        rho = self.p.noise_corr
        a = np.sqrt(1.0 - rho * rho)
        eps[:, 0] = white[:, 0]
        for t in range(1, self.T):
            eps[:, t] = rho * eps[:, t - 1] + a * white[:, t]
        scale = self.rng.choice([0.5, 1.0, 1.8], size=K, p=[0.3, 0.5, 0.2])
        sig = self.sig.copy()
        sig[0] *= float(np.clip(3.0 / max(v0, 3.0), 0.35, 1.0))   # less steering noise at speed
        eps *= scale[:, None, None] * sig
        eps[0] = 0.0
        return eps

    def _lambda(self, Sc):
        """Temperature chosen so that the effective sample size is about ess_frac * K."""
        target = max(6.0, self.p.ess_frac * len(Sc))
        lo, hi = 1e-4, max(float(Sc.max()), 1.0) * 10.0
        for _ in range(16):
            mid = np.sqrt(lo * hi)
            w = np.exp(-Sc / mid)
            ess = w.sum() ** 2 / (np.sum(w * w) + 1e-30)
            if ess < target:
                lo = mid
            else:
                hi = mid
        return np.sqrt(lo * hi)

    # ------------------------------------------------------------------ rollout
    def _rollout(self, Uk, grid, ref, v0, d0, r_car):
        p = self.p
        K, T, _ = Uk.shape
        dt, L = self.dt, p.wheelbase
        ax, ay = ref[:-1, 0], ref[:-1, 1]
        sx, sy = ref[1:, 0] - ax, ref[1:, 1] - ay
        sl2 = sx * sx + sy * sy + 1e-9
        rv, rs, rth = ref[:, 2], ref[:, 3], ref[:, 4]
        ds_seg, dv_seg = rs[1:] - rs[:-1], rv[1:] - rv[:-1]

        x = np.zeros(K)
        y = np.zeros(K)
        yaw = np.zeros(K)
        v = np.full(K, float(v0))
        d = np.full(K, float(d0))
        cost = np.zeros(K)
        alive = np.ones(K, dtype=bool)
        s_last = np.zeros(K)
        rows = np.arange(K)
        for t in range(T):
            sc, vc = Uk[:, t, 0], Uk[:, t, 1]
            d = d + np.clip(sc - d, -p.steer_rate * dt, p.steer_rate * dt)
            v = v + np.clip(vc - v, -p.a_dec * dt, p.a_acc * dt)
            x = x + v * np.cos(yaw) * dt
            y = y + v * np.sin(yaw) * dt
            yaw = yaw + v * np.tan(d) / L * dt
            c, s_ = np.cos(yaw), np.sin(yaw)
            mind = np.full(K, 1e9)
            for o in p.circle_offsets:
                mind = np.minimum(mind, grid.clearance(x + o * c, y + o * s_))
            mind = mind - self._rad
            hit = alive & (mind < 0.0)
            cost += np.where(hit, p.w_coll + p.w_coll_t * (T - t), 0.0)
            alive &= ~hit

            px = x[:, None] - ax
            py = y[:, None] - ay
            tt = np.clip((px * sx + py * sy) / sl2, 0.0, 1.0)
            qx = px - tt * sx
            qy = py - tt * sy
            d2 = qx * qx + qy * qy
            j = np.argmin(d2, axis=1)
            d2m, tj = d2[rows, j], tt[rows, j]
            s_here = rs[j] + tj * ds_seg[j]
            vref = rv[j] + tj * dv_seg[j]
            e = wrap(yaw - rth[j])
            alat = np.maximum(np.abs(v * v * np.tan(d) / L) - p.a_lat_mppi, 0.0)
            clr = np.maximum(p.clear_margin - mind, 0.0)
            step = (p.w_path * d2m + p.w_head * e * e + p.w_speed * (v - vref) ** 2
                    + p.w_lat * alat * alat + p.w_steer * d * d + p.w_clear * clr * clr)
            cost += np.where(alive, step, 0.0)
            s_last = np.where(alive, s_here, s_last)
        cost -= p.w_prog * s_last
        cost += p.w_dsteer * np.sum(np.diff(Uk[:, :, 0], axis=1) ** 2, axis=1)
        cost += p.w_dv * np.sum(np.diff(Uk[:, :, 1], axis=1) ** 2, axis=1)
        return cost

    # ------------------------------------------------------------------ public
    def solve(self, grid, ref, v0, d0, now):
        """ref: (M,5) x, y, v, s, theta in the body frame. Returns (steering, speed)."""
        t0 = time.perf_counter()
        p = self.p
        self._shift(now)
        # already touching/very close to a wall: shrink the collision radius so paths can escape
        c0 = min(float(grid.clearance(np.array([o]), np.array([0.0]))[0]) for o in p.circle_offsets)
        self._rad = min(p.car_radius, max(0.10, c0 - 0.01))
        eps = self._noise(self.K, v0)
        Uk = self.U[None] + eps
        Uk[:, :, 0] = np.clip(Uk[:, :, 0], -p.steer_max, p.steer_max)
        Uk[:, :, 1] = np.clip(Uk[:, :, 1], 0.0, p.v_max)
        # if the car is already close to a wall, only penalise getting worse (else every sample "collides")
        c0 = min(float(grid.clearance(np.array([o]), np.array([0.0]))[0]) for o in p.circle_offsets)
        r_car = min(p.car_radius, max(0.08, c0 - 0.03))
        S = self._rollout(Uk, grid, ref, v0, d0, r_car)
        Sc = S - S.min()
        w = np.exp(-Sc / self._lambda(Sc))
        w /= w.sum()
        self.U = self.U + np.tensordot(w, eps, axes=(0, 0))
        self.U[:, 0] = np.clip(self.U[:, 0], -p.steer_max, p.steer_max)
        self.U[:, 1] = np.clip(self.U[:, 1], 0.0, p.v_max)
        pad = np.pad(self.U[:, 0], 1, mode="edge")
        self.U[:, 0] = np.convolve(pad, [0.25, 0.5, 0.25], mode="valid")
        self.t_last = now
        el = time.perf_counter() - t0
        self.last_ms = 1000.0 * el
        if el > p.solve_budget:
            self.K = max(p.k_min, int(self.K * 0.88))
        elif el < 0.6 * p.solve_budget:
            self.K = min(p.k_max, int(self.K * 1.08) + 1)
        return float(self.U[0, 0]), float(self.U[0, 1])
