"""Nonlinear dynamic single-track (bicycle) model of the competition simulator, vectorised for MPPI.

State (CoG): x, y, yaw, v (speed along the velocity vector), beta (slip angle), r (yaw rate),
delta (actual steering angle). Inputs are what we publish: steering-angle and speed commands.

Same physics as the simulator:
  * steering servo   delta_dot = clip(kp * (delta_cmd - delta), +-sv_max)
  * speed servo      a = kp * (v_cmd - v), kp = 10 a_max / v_max (accelerating) or
                     10 a_max / |v_min| (braking), limited to [-a_max, a_max * min(1, v_switch / v)]
  * lateral dynamics linear-tyre single-track model with load transfer (g*l -/+ a*h),
                     kinematic below 0.5 m/s
The lateral (beta, r) subsystem is stiff at low speed, so it is integrated with implicit Euler:
unconditionally stable at the MPPI step and exact in steady state (understeer, slip).
"""
import numpy as np


class Model:
    def __init__(self, veh):
        self.veh = veh
        V = veh
        self.L = V.L
        self.kp_s = V.steer_kp
        self.kp_acc = 10.0 * V.a_max / V.v_max
        self.kp_brk = 10.0 * V.a_max / (-V.v_min)

    # ------------------------------------------------------------------ actuators
    def steer_step(self, d, d_cmd, dt):
        """Saturated first-order steering servo, exact for a constant command over dt."""
        V = self.veh
        d_cmd = np.clip(d_cmd, -V.s_max, V.s_max)
        e = d_cmd - d
        lin = e * (1.0 - np.exp(-self.kp_s * dt))
        lim = V.sv_max * dt
        return d + np.clip(lin, -lim, lim)

    def accel(self, v, v_cmd):
        V = self.veh
        dv = v_cmd - v
        a = np.where(dv > 0.0, self.kp_acc * dv, self.kp_brk * dv)
        a_up = V.a_max * np.minimum(1.0, V.v_switch / np.maximum(v, 1e-3))
        return np.clip(a, -V.a_max, a_up)

    def speed_step(self, v, v_cmd, dt):
        """Speed servo integrated exactly over dt for a constant command: saturated at the
        acceleration limit until the error is small enough, then exponential."""
        V = self.veh
        e0 = v_cmd - v
        up = e0 > 0.0
        kp = np.where(up, self.kp_acc, self.kp_brk)
        lim = np.where(up, V.a_max * np.minimum(1.0, V.v_switch / np.maximum(v, 1e-3)), V.a_max)
        ae = np.abs(e0)
        e_sat = lim / kp
        t_s = np.maximum(ae - e_sat, 0.0) / lim          # time spent saturated
        sgn = np.where(up, 1.0, -1.0)
        sat_all = t_s >= dt
        v_sat = v + sgn * lim * dt
        rest = np.maximum(dt - t_s, 0.0)
        e_after = np.minimum(ae, e_sat) * np.exp(-kp * rest)
        v_lin = v_cmd - sgn * e_after
        return np.maximum(np.where(sat_all, v_sat, v_lin), 0.0)

    # ------------------------------------------------------------------ one step
    def step(self, s, d_cmd, v_cmd, dt):
        """s: tuple (x, y, yaw, v, beta, r, delta) of arrays. Returns the next state tuple."""
        x, y, yaw, v, beta, r, d = s
        V = self.veh
        d = self.steer_step(d, d_cmd, dt)
        v_new = self.speed_step(v, v_cmd, dt)
        a = (v_new - v) / dt
        vm = np.maximum(0.5 * (v + v_new), 0.5)

        # implicit Euler for [beta, r]
        glr = V.g * V.lr - a * V.h
        glf = V.g * V.lf + a * V.h
        k1 = V.mu / (vm * self.L)
        k2 = V.mu * V.m / (V.I * self.L)
        a11 = -k1 * (V.C_Sr * glf + V.C_Sf * glr)
        a12 = k1 * (V.C_Sr * glf * V.lr - V.C_Sf * glr * V.lf) / vm - 1.0
        a21 = k2 * (V.lr * V.C_Sr * glf - V.lf * V.C_Sf * glr)
        a22 = -k2 * (V.lf * V.lf * V.C_Sf * glr + V.lr * V.lr * V.C_Sr * glf) / vm
        b1 = k1 * V.C_Sf * glr
        b2 = k2 * V.lf * V.C_Sf * glr
        r1 = beta + dt * b1 * d
        r2 = r + dt * b2 * d
        m11, m12, m21, m22 = 1.0 - dt * a11, -dt * a12, -dt * a21, 1.0 - dt * a22
        det = m11 * m22 - m12 * m21
        beta_d = (m22 * r1 - m12 * r2) / det
        r_d = (m11 * r2 - m21 * r1) / det

        # kinematic below 0.5 m/s (as the simulator)
        tan_d = np.tan(d)
        beta_k = np.arctan(tan_d * V.lr / self.L)
        r_k = v_new * np.cos(beta_k) * tan_d / self.L
        kin = v_new < 0.5
        beta_n = np.where(kin, beta_k, beta_d)
        r_n = np.where(kin, r_k, r_d)

        yaw_n = yaw + 0.5 * (r + r_n) * dt
        hm = 0.5 * (yaw + beta + yaw_n + beta_n)
        vmid = 0.5 * (v + v_new)
        x_n = x + vmid * np.cos(hm) * dt
        y_n = y + vmid * np.sin(hm) * dt
        return (x_n, y_n, yaw_n, v_new, beta_n, r_n, d)

    # ------------------------------------------------------------------ helpers
    def steady_steer(self, kappa, v):
        """Steering angle for a steady turn of curvature kappa at speed v (linear model)."""
        return np.arctan(self.L * kappa) + self.veh.k_us * v * v * kappa


def state_from_odom(veh, x_rear, y_rear, yaw, vx, vy, r, delta):
    """Odometry (rear axle pose, CoG velocity in body frame) -> model state at the CoG."""
    c, s = np.cos(yaw), np.sin(yaw)
    v = float(np.hypot(vx, vy))
    beta = float(np.arctan2(vy, vx)) if v > 0.05 else 0.0
    if vx < 0.0:                      # reversing: the model only handles forward motion
        v, beta = 0.0, 0.0
    return (x_rear + veh.lr * c, y_rear + veh.lr * s, yaw, v, beta, r, delta)
