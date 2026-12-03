"""All numbers in one place. The node takes no arguments, so these defaults are what runs.

Vehicle values are copied from the competition simulator (f1tenth_gym dev-jax @ ec3b1a4,
`F1TENTH_VEHICLE_PARAMETERS`, single-track model, speed/steering-angle P servos).
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Vehicle:
    mu: float = 1.0489
    C_Sf: float = 4.718          # normalised cornering stiffness, front (1/rad)
    C_Sr: float = 5.4562         # rear
    lf: float = 0.15875          # CoG -> front axle (m)
    lr: float = 0.17145          # CoG -> rear axle (m); odometry reports the rear axle
    h: float = 0.074             # CoG height (m)
    m: float = 3.74
    I: float = 0.04712
    s_max: float = 0.4189        # steering angle limit (rad)
    sv_max: float = 3.2          # steering rate limit (rad/s)
    v_switch: float = 7.319      # above this the drive force falls off: a <= a_max * v_switch / v
    a_max: float = 9.51
    v_min: float = -5.0
    v_max: float = 20.0
    width: float = 0.31
    length: float = 0.58
    body_dx: float = 0.1651      # collision box centre ahead of the rear axle (wheelbase / 2)
    lidar_dx: float = 0.275      # LiDAR ahead of the rear axle
    g: float = 9.81

    @property
    def L(self):
        return self.lf + self.lr

    @property
    def steer_kp(self):          # simulator steering-angle servo gain (saturated at sv_max)
        return 10.0 * self.sv_max / (2.0 * self.s_max)

    @property
    def k_us(self):
        """Understeer gradient of the linear single-track model (rad per m/s^2 of lateral accel)."""
        return (1.0 / self.C_Sf - 1.0 / self.C_Sr) / (self.mu * self.g)


@dataclass
class Params:
    veh: Vehicle = Vehicle()

    # ---------------------------------------------------------------- control loop
    control_hz: float = 40.0
    latency: float = 0.025        # s: the command is applied about this long after the state was read

    # ---------------------------------------------------------------- safety geometry
    # three circles along the body cover the 0.58 x 0.31 box (radius 0.18), plus a margin
    circle_dx: tuple = (-0.19, 0.0, 0.19)   # relative to the box centre
    car_radius: float = 0.19

    # ---------------------------------------------------------------- local LiDAR grid (base_link frame)
    grid_res: float = 0.10
    grid_x: tuple = (-2.0, 16.0)
    grid_y: tuple = (-9.0, 9.0)
    esdf_cap: float = 3.0

    # ---------------------------------------------------------------- global map (practice / first lap)
    map_res: float = 0.08
    map_size: float = 400.0       # m, square, centred on the start; cropped before processing
    map_every: int = 2            # integrate every n-th control tick
    loop_min_dist: float = 60.0   # m driven before a loop closure is accepted
    loop_close_dist: float = 1.5  # m from the start point (heading must agree)

    # ---------------------------------------------------------------- track / raceline
    center_ds: float = 0.20       # centerline sample spacing (m)
    race_ds: float = 0.20
    wall_margin: float = 0.42     # raceline keeps the car centre this far from walls (m)
    wall_margin_tight: float = 0.33   # floor where the track is narrow
    raceline_len_weight: float = 0.02

    # ---------------------------------------------------------------- speed profile
    v_top: float = 20.0           # hard cap on any commanded speed (simulator limit is 20)
    a_brake: float = 7.5          # planned braking (simulator max 9.51)
    brake_growth: float = 3.0     # 1/s: braking may make the lateral dynamics at most this unstable
    # (hard limit on every speed command: the servo brakes 19 m/s^2 per m/s)
    plan_brake_frac: float = 0.4  # the speed plan brakes with this share of that, the rest is reserve
    a_accel: float = 8.0          # planned accel below v_switch (then a_max * v_switch / v)
    steer_use: float = 0.36       # max steering angle the profile plans with (limit 0.419)
    v_min_plan: float = 2.0
    steer_rate_use: float = 1.6   # rad/s of the 3.2 rad/s servo the plan may need for curvature changes

    # ---------------------------------------------------------------- learning the limits (practice)
    seg_len: float = 5.0          # m per calibration segment
    a_lat0: float = 11.0          # first calibration lap: lateral accel limit (m/s^2)
    a_lat_gain: float = 1.2       # next lap without a collision: x this
    a_lat_cap: float = 30.0
    v_top0: float = 14.0          # first calibration lap top speed
    v_top_step: float = 2.0
    err_ok: float = 0.60          # m tracking error that still counts as "stable"
    clear_ok: float = 0.08        # m body clearance that still counts as "stable"
    slip_bad: float = 0.45        # rad slip angle that counts as "unstable"
    fail_back: float = 12.0       # m before a failed segment that is also slowed
    fail_factor: float = 0.82
    race_factor: float = 0.92     # race uses this share of the proven lateral accel and top speed
    a_lat_default: float = 9.0    # no calibration available (race with an empty folder)
    v_top_default: float = 13.0

    # ---------------------------------------------------------------- reactive (no map yet)
    react_v_max: float = 6.0
    react_a_lat: float = 5.0
    react_free: float = 0.40      # cell must be this far from any hit to be used by the local path
    react_len: float = 14.0       # m, path length handed to MPPI

    # ---------------------------------------------------------------- MPPI
    horizon: int = 30
    dt: float = 0.05
    k_samples: int = 384
    k_min: int = 128
    k_max: int = 1024
    solve_budget: float = 0.017   # s, K adapts to stay near this
    policy_frac: float = 0.5      # share of samples drawn around a pure-pursuit policy
    sigma_steer: float = 0.10
    steer_noise_v: float = 4.0    # above this speed the steering noise shrinks like 1/v
    sigma_v: float = 1.0
    noise_rho: float = 0.8        # temporal correlation of the steering noise
    ess_frac: float = 0.06
    w_line: float = 12.0          # (lateral offset - raceline offset)^2
    w_head: float = 3.0
    w_v_over: float = 10.0
    w_v_under: float = 0.6
    w_prog: float = 2.0           # reward per metre of progress at the horizon end
    w_clear: float = 60.0
    clear_soft: float = 0.25      # m, body clearance below which cost grows
    w_coll: float = 4000.0
    w_slip: float = 20.0
    slip_ok: float = 0.12         # rad
    w_dsteer: float = 30.0
    w_steer: float = 0.0
    pp_lookahead: tuple = (0.6, 0.18)   # pure-pursuit policy: L_d = a + b * v

    # ---------------------------------------------------------------- recovery
    stuck_time: float = 1.2
    reverse_time: float = 0.9
    reverse_speed: float = -1.5
