"""Path tracking used by the 100 Hz loop and, vectorised, inside the MPPI rollouts.

Lateral : gain-scheduled LQR (lqr.py) on the offset from the reference line (+ an MPPI offset),
          with steady-turn feed-forward for the curvature a little ahead.
Speed   : acceleration feed-forward from the speed profile + P on the speed error, jerk-limited,
          turned into the speed command the simulator's P speed servo needs to produce it
          (v_cmd = v + a / kp, kp = 4.755 accelerating, 19.02 braking).
"""

import numpy as np

from .lqr import LateralLQR


def wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class Tracker:
    def __init__(self, p, fast_dt, roll_dt):
        self.p = p
        self.veh = p.veh
        self.lqr_fast = LateralLQR(p.veh, fast_dt, delay=True, q=p.lqr_q, r=p.lqr_r,
                                   r_rate=p.lqr_r_rate, ay_env=p.ay_env)
        # the rollouts hold each command for roll_dt: same costs, the rate penalty per second kept
        self.lqr_roll = LateralLQR(p.veh, roll_dt, delay=False, q=p.lqr_q, r=p.lqr_r,
                                   r_rate=p.lqr_r_rate * fast_dt / roll_dt, ay_env=p.ay_env)
        self.kp_acc = 10.0 * p.veh.a_max / p.veh.v_max
        self.kp_brk = 10.0 * p.veh.a_max / (-p.veh.v_min)

    # ------------------------------------------------------------------ reference errors
    def errors(self, ref, x, y, yaw, beta, v, de=0.0, dv=0.0):
        """Returns dict of arrays: ok, idx, s, e (offset from line + de), epsi, kappa (preview),
        vref (preview, + dv), aff (profile acceleration ahead).

        Everything is interpolated at the car's continuous position along the line: with the
        nearest sample alone, the heading reference would jump by kappa * ds every 0.2 m and the
        LQR would turn each jump into a steering spike."""
        p = self.p
        idx, s, e, ok = ref.field.lookup(x, y)
        f = ref.field
        n = ref.N
        q = idx + (s - f.s[idx]) / f.ds[idx]          # continuous index of the car

        def at(arr, qq, angle=False):
            fl = np.floor(qq)
            w = qq - fl
            i0 = fl.astype(np.int64)
            if ref.closed:
                i0 = i0 % n
                i1 = (i0 + 1) % n
            else:
                i0 = np.clip(i0, 0, n - 1)
                i1 = np.minimum(i0 + 1, n - 1)
            a0, a1 = arr[i0], arr[i1]
            return a0 + w * (wrap(a1 - a0) if angle else (a1 - a0))

        vv = np.maximum(v, 0.5)
        dq = 1.0 / ref.ds
        e_rel = e - at(ref.alpha, q) - de
        psi = at(ref.psi_r, q, angle=True)
        fr = f.raster.frame
        epsi = wrap(yaw - psi - (0.0 if fr is None else fr[2]))
        kap = at(ref.kappa, q + vv * p.kappa_preview * dq)
        vr = at(ref.vref, q + vv * p.speed_preview * dq)
        vr2 = at(ref.vref, q + (vv * p.speed_preview + p.aff_span) * dq)
        aff = (vr2 * vr2 - vr * vr) / (2.0 * p.aff_span)
        return dict(ok=ok, idx=idx, s=s, e=e_rel, epsi=epsi, kappa=kap,
                    vref=np.maximum(vr + dv, 0.0), aff=aff)

    # ------------------------------------------------------------------ lateral
    def steer(self, lqr, err, v, a, beta, r, delta, u_prev=None):
        return lqr.control(v, a, err["e"], err["epsi"], beta, r, delta, err["kappa"], u_prev)

    # ------------------------------------------------------------------ longitudinal
    def accel_limits(self, v):
        p, veh = self.p, self.veh
        up = np.minimum(p.a_accel, veh.a_max * np.minimum(1.0, veh.v_switch / np.maximum(v, 0.1)))
        return up, p.a_brake_ctrl

    def accel(self, err, v, a_prev, dt):
        """Jerk-limited desired acceleration."""
        p = self.p
        a = err["aff"] + p.k_speed * (err["vref"] - v)
        up, dn = self.accel_limits(v)
        a = np.clip(a, -dn, up)
        j = p.jerk * dt
        return np.clip(a, a_prev - j, a_prev + j)

    def speed_cmd(self, v, a, vmax=None):
        """Speed command that makes the simulator's P speed servo produce acceleration a. While
        accelerating it never asks for more than vmax (no overshoot past the planned speed)."""
        cmd = np.where(a >= 0.0, v + a / self.kp_acc, v + a / self.kp_brk)
        if vmax is not None:
            cmd = np.where(a >= 0.0, np.minimum(cmd, np.maximum(vmax, v)), cmd)
        return np.maximum(cmd, 0.0)
