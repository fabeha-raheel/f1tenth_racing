"""Speed profile along the raceline: knows every corner in advance and when to brake for it.

Limits, all from the simulator's own vehicle model:
  * slip angle       steady-state slip <= slip(s) (what practice proved stable there), and slip
                     build-up rate on corner entry; plus a global lateral accel cap a_lat_max
  * steering         atan(L kappa) + K_us v^2 kappa <= steer_use (linear-tyre understeer)
  * acceleration     a_accel, falling as a_max * v_switch / v above v_switch
  * braking          a_brake, but never more than keeps the car directionally stable: braking moves
                     load to the front axle and the single-track model becomes oversteering (it
                     spins in the simulator). stable_decel(v) is the largest deceleration whose
                     lateral-dynamics eigenvalues stay below `growth` 1/s at speed v.
Forward and backward passes run twice around the closed loop so the start/finish seam is consistent.
"""
import math

import numpy as np
from scipy.ndimage import minimum_filter1d


def lateral_eig(veh, v, a):
    """Largest real part of the eigenvalues of the (beta, r) dynamics at speed v, accel a."""
    L = veh.L
    glr = veh.g * veh.lr - a * veh.h
    glf = veh.g * veh.lf + a * veh.h
    k1 = veh.mu / (v * L)
    k2 = veh.mu * veh.m / (veh.I * L)
    a11 = -k1 * (veh.C_Sr * glf + veh.C_Sf * glr)
    a12 = k1 * (veh.C_Sr * glf * veh.lr - veh.C_Sf * glr * veh.lf) / v - 1.0
    a21 = k2 * (veh.lr * veh.C_Sr * glf - veh.lf * veh.C_Sf * glr)
    a22 = -k2 * (veh.lf ** 2 * veh.C_Sf * glr + veh.lr ** 2 * veh.C_Sr * glf) / v
    tr = a11 + a22
    det = a11 * a22 - a12 * a21
    disc = tr * tr / 4.0 - det
    if disc >= 0.0:
        return tr / 2.0 + math.sqrt(disc)
    return tr / 2.0


def stable_decel(veh, v, growth):
    """Largest deceleration (>= 0) at speed v with lateral eigenvalues <= growth."""
    v = max(v, 0.6)
    if lateral_eig(veh, v, -veh.a_max) <= growth:
        return veh.a_max
    lo, hi = 0.0, veh.a_max
    if lateral_eig(veh, v, 0.0) > growth:
        return 0.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if lateral_eig(veh, v, -mid) <= growth:
            lo = mid
        else:
            hi = mid
    return lo


class DecelTable:
    def __init__(self, veh, growth, a_brake, frac=1.0):
        self.v = np.arange(0.0, 21.0, 0.25)
        self.a = np.array([min(a_brake, frac * stable_decel(veh, v, growth)) for v in self.v])

    def __call__(self, v):
        return float(np.interp(v, self.v, self.a))


def speed_profile(kappa, ds, slip, v_top, veh, p, growth=None):
    """kappa, ds, slip (steady-state slip limit), v_top: arrays (or scalars) along the closed
    raceline. Returns speeds per point."""
    growth = p.brake_growth if growth is None else growth
    n = len(kappa)
    ak = np.abs(kappa)
    a_lat = np.full(n, float(p.a_lat_max))
    slip = np.broadcast_to(np.asarray(slip, float), (n,))
    v_top = np.broadcast_to(np.asarray(v_top, float), (n,))
    v_lat = np.sqrt(a_lat / np.maximum(ak, 1e-4))
    room = p.steer_use - np.arctan(veh.L * ak)
    v_steer = np.where(room > 0.0, np.sqrt(np.maximum(room, 0.0) / (veh.k_us * np.maximum(ak, 1e-4))), p.v_min_plan)
    # steering rate: the steady-state steering (L + K_us v^2) kappa changes along s, the servo
    # can only move sv_use rad/s -> v (L + K_us v^2) |dkappa/ds| <= sv_use
    dk = np.abs(np.roll(kappa, -1) - np.roll(kappa, 1)) / np.maximum(ds + np.roll(ds, 1), 1e-3)
    dk = np.maximum(dk, np.roll(dk, 1))
    dk = np.maximum(dk, np.roll(dk, -1))
    vg = np.linspace(0.5, veh.v_max, 400)
    rate = vg[None, :] * (veh.L + veh.k_us * vg[None, :] ** 2) * dk[:, None]     # (n, 400)
    okv = rate <= p.steer_rate_use
    v_rate = np.where(okv.all(axis=1), veh.v_max, vg[np.argmin(okv, axis=1)] - (vg[1] - vg[0]))
    # slip angle: with linear tyres the car slides ~0.017 rad per m/s^2 of lateral accel; limit the
    # steady-state slip and how fast it has to build up (turn-in at speed)
    from .lqr import steady_turn
    _, bss, _ = steady_turn(veh, vg[None, :], kappa[:, None])                 # (n, 400)
    ok_slip = np.abs(bss) <= slip[:, None]
    dbs = np.abs(np.roll(bss, -1, 0) - np.roll(bss, 1, 0)) / np.maximum(ds + np.roll(ds, 1), 1e-3)[:, None]
    dbs = np.maximum(dbs, np.maximum(np.roll(dbs, 1, 0), np.roll(dbs, -1, 0)))
    ok_slip &= vg[None, :] * dbs <= p.slip_rate_use
    v_slip = np.where(ok_slip.all(axis=1), veh.v_max, vg[np.argmin(ok_slip, axis=1)] - (vg[1] - vg[0]))
    v = np.minimum(np.minimum(np.minimum(np.minimum(v_lat, v_steer), v_rate), v_slip), v_top)
    v = np.maximum(v, p.v_min_plan)
    # corner complexes: no short burst of acceleration between two corners (smooth speed, no jerks)
    if p.plan_smooth_m > 0.0:
        k = int(round(p.plan_smooth_m / max(float(np.median(ds)), 1e-3)))
        if k > 0:
            v = minimum_filter1d(v, 2 * k + 1, mode="wrap")
    dec = DecelTable(veh, growth, p.a_brake, p.plan_brake_frac)

    def a_acc(vi):
        return min(p.a_accel, veh.a_max * min(1.0, veh.v_switch / max(vi, 0.1))) * 0.9

    for _ in range(2):
        for i in range(n):
            j = (i + 1) % n
            vj = math.sqrt(v[i] * v[i] + 2.0 * a_acc(v[i]) * ds[i])
            if vj < v[j]:
                v[j] = vj
    for _ in range(2):
        for i in range(n - 1, -1, -1):
            j = (i + 1) % n
            ay = v[j] * v[j] * ak[j]
            share = max(math.sqrt(max(1.0 - (ay / max(a_lat[j], 1e-3)) ** 2, 0.0)), 0.5)
            vi = math.sqrt(v[j] * v[j] + 2.0 * dec(v[j]) * share * ds[i])
            vi = math.sqrt(v[j] * v[j] + 2.0 * dec(vi) * share * ds[i])     # decel at the faster end
            if vi < v[i]:
                v[i] = vi
    return v


def lap_time(v, ds):
    return float(np.sum(ds / np.maximum(v, 0.1)))
