"""Gain-scheduled LQR for path tracking with the simulator's dynamic single-track model.

Error state (all relative to the steady turn on the reference curvature):
    e_y   lateral offset from the reference line (left +)
    e_psi body heading - line heading (+ beta_ss: in a steady turn the body points inwards by -beta)
    beta  slip angle            - beta_ss
    r     yaw rate              - v kappa
    delta actual steering angle - delta_ss       (steering servo: delta_dot = kp (u - delta))
    u_prev previous command     - delta_ss       (one control period of delay, if delay=True)
Input: steering command u = delta_ss - K x.

The lateral dynamics depend on speed v and on longitudinal acceleration a (load transfer: braking makes
the car oversteer and, above a few m/s^2 at speed, unstable). Gains are solved once for a grid of
(v, a) with the discrete Riccati equation and interpolated, so hard braking is actively stabilised.
"""
import numpy as np
from scipy.linalg import expm, solve_discrete_are


def lateral_ab(veh, v, a):
    """Continuous (beta, r) dynamics matrices at speed v, accel a. Scalars or arrays."""
    v = np.maximum(v, 0.5)
    L = veh.L
    glr = veh.g * veh.lr - a * veh.h
    glf = veh.g * veh.lf + a * veh.h
    k1 = veh.mu / (v * L)
    k2 = veh.mu * veh.m / (veh.I * L)
    a11 = -k1 * (veh.C_Sr * glf + veh.C_Sf * glr)
    a12 = k1 * (veh.C_Sr * glf * veh.lr - veh.C_Sf * glr * veh.lf) / v - 1.0
    a21 = k2 * (veh.lr * veh.C_Sr * glf - veh.lf * veh.C_Sf * glr)
    a22 = -k2 * (veh.lf ** 2 * veh.C_Sf * glr + veh.lr ** 2 * veh.C_Sr * glf) / v
    b1 = k1 * veh.C_Sf * glr
    b2 = k2 * veh.lf * veh.C_Sf * glr
    return a11, a12, a21, a22, b1, b2


def steady_turn(veh, v, kappa, a=0.0):
    """Steady cornering on curvature kappa at speed v: (delta_ss, beta_ss, r_ss)."""
    a11, a12, a21, a22, b1, b2 = lateral_ab(veh, v, a)
    r = np.maximum(v, 0.5) * kappa
    # a11 beta + b1 delta = -a12 r ; a21 beta + b2 delta = -a22 r
    det = a11 * b2 - b1 * a21
    beta = (-a12 * r * b2 + b1 * a22 * r) / det
    delta = (-a11 * a22 * r + a21 * a12 * r) / det
    return delta, beta, v * kappa


class LateralLQR:
    """u_prev is always part of the state: with delay=True it is the command acting now (one period
    of delay), with delay=False it only remembers the last command. r_rate penalises (u - u_prev)^2,
    which keeps the steering smooth and inside the servo's 3.2 rad/s."""

    def __init__(self, veh, dt, delay=True, q=(30.0, 30.0, 0.5, 0.05, 1.0), r=3.0, r_rate=0.0,
                 v_grid=None, a_grid=None, ay_env=None):
        self.veh = veh
        self.ay_env = ay_env
        self.dt = dt
        self.delay = delay
        self.v_grid = np.arange(0.5, 20.51, 0.5) if v_grid is None else np.asarray(v_grid, float)
        self.a_grid = (np.array([-9.51, -7.5, -6.0, -4.5, -3.0, -1.5, 0.0, 2.0, 4.0, 6.5, 9.51])
                       if a_grid is None else np.asarray(a_grid, float))
        Q = np.diag(list(q) + [r_rate])
        R = np.array([[r + r_rate]])
        S = np.zeros((6, 1))
        S[5, 0] = -r_rate
        K = np.zeros((len(self.v_grid), len(self.a_grid), 6))
        for i, v in enumerate(self.v_grid):
            for j, a in enumerate(self.a_grid):
                Ad, Bd = self._discrete(v, a)
                try:
                    P = solve_discrete_are(Ad, Bd, Q, R, s=S)
                    K[i, j] = np.linalg.solve(R + Bd.T @ P @ Bd, Bd.T @ P @ Ad + S.T).ravel()
                except (np.linalg.LinAlgError, ValueError):
                    K[i, j] = K[i - 1, j] if i else 0.0
        self.K = K

    def _discrete(self, v, a):
        veh = self.veh
        a11, a12, a21, a22, b1, b2 = lateral_ab(veh, v, a)
        kp = veh.steer_kp
        Ac = np.array([[0, v, v, 0, 0],
                       [0, 0, 0, 1, 0],
                       [0, 0, a11, a12, b1],
                       [0, 0, a21, a22, b2],
                       [0, 0, 0, 0, -kp]], dtype=float)
        Bc = np.array([[0], [0], [0], [0], [kp]], dtype=float)
        M = np.zeros((6, 6))
        M[:5, :5] = Ac
        M[:5, 5:] = Bc
        E = expm(M * self.dt)
        Ad, Bd = E[:5, :5], E[:5, 5:]
        A2 = np.zeros((6, 6))
        B2 = np.zeros((6, 1))
        A2[:5, :5] = Ad
        if self.delay:                 # the previous command is what acts during this period
            A2[:5, 5:] = Bd
        else:
            B2[:5] = Bd
        B2[5, 0] = 1.0
        return A2, B2

    def gains(self, v, a):
        """Bilinear interpolation of K over (v, a). v, a: arrays of the same shape -> (..., nx)."""
        v = np.clip(v, self.v_grid[0], self.v_grid[-1])
        a = np.clip(a, self.a_grid[0], self.a_grid[-1])
        fi = np.interp(v, self.v_grid, np.arange(len(self.v_grid)))
        fj = np.interp(a, self.a_grid, np.arange(len(self.a_grid)))
        i0 = np.minimum(fi.astype(int), len(self.v_grid) - 2)
        j0 = np.minimum(fj.astype(int), len(self.a_grid) - 2)
        ti = (fi - i0)[..., None]
        tj = (fj - j0)[..., None]
        K = self.K
        return ((1 - ti) * (1 - tj) * K[i0, j0] + ti * (1 - tj) * K[i0 + 1, j0]
                + (1 - ti) * tj * K[i0, j0 + 1] + ti * tj * K[i0 + 1, j0 + 1])

    def control(self, v, a, e_y, e_psi, beta, r, delta, kappa, u_prev=None):
        """Steering command (arrays or scalars). kappa: preview curvature of the reference."""
        veh = self.veh
        d_ss, b_ss, r_ss = steady_turn(veh, v, kappa, a)
        K = self.gains(np.asarray(v, float), np.asarray(a, float))
        x = [e_y, e_psi + b_ss, beta - b_ss, r - r_ss, delta - d_ss,
             (d_ss if u_prev is None else u_prev) - d_ss]
        fb = sum(K[..., k] * x[k] for k in range(6))
        u = d_ss - fb
        if self.ay_env is not None:
            # steering envelope: never more than a steady turn at ay_env needs at this speed
            vv = np.maximum(v, 0.5)
            cap = np.abs(steady_turn(veh, vv, self.ay_env / (vv * vv), a)[0]) + 0.03
            cap = np.maximum(cap, np.abs(d_ss) + 0.03)
            u = np.clip(u, -cap, cap)
        return np.clip(u, -veh.s_max, veh.s_max)
