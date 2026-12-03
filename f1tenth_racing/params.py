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
    fast_hz: float = 100.0        # tracking loop (LQR + speed), same rate as the simulator physics
    plan_hz: float = 20.0         # MPPI / LiDAR / mapping loop
    latency: float = 0.01         # s: a command is applied about this long after the state was read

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
    map_every: int = 1            # integrate every n-th planning tick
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
    a_lat_max: float = 45.0       # global lateral accel cap (slip is the per-segment limit)
    a_brake: float = 7.5          # braking the speed plan may use
    brake_growth: float = 1e3     # 1/s: optional stability cap on planned braking (off: the LQR stabilises it)
    plan_brake_frac: float = 1.0  # share of the braking table the plan uses
    a_accel: float = 9.0          # accel below v_switch (then a_max * v_switch / v)
    steer_use: float = 0.32       # max steering angle the profile plans with (limit 0.419)
    v_min_plan: float = 2.0
    steer_rate_use: float = 1.0   # rad/s of the 3.2 rad/s servo the plan may need for curvature changes
    plan_smooth_m: float = 2.0    # m: corner speed limit = min over +- this (no bursts between corners)
    slip_rate_use: float = 2.5    # rad/s: how fast the slip may have to build up (turn-in)

    # ---------------------------------------------------------------- tracking (100 Hz)
    lqr_q: tuple = (5.0, 15.0, 2.0, 1.0, 1.0)    # e_y, e_psi, beta, r, delta (beta, r: damp the yaw mode)
    lqr_r: float = 3.0
    lqr_r_rate: float = 300.0     # weight on (u - u_prev)^2 per 10 ms: smooth steering
    kappa_preview: float = 0.10   # s of curvature preview (servo lag + delay + yaw/slip build-up)
    speed_preview: float = 0.10   # s
    aff_span: float = 1.0         # m over which the profile acceleration is measured
    k_speed: float = 2.5          # 1/s, speed error feedback
    jerk: float = 30.0            # m/s^3, smooth acceleration changes
    a_brake_ctrl: float = 8.5     # deceleration the speed loop may command
    ay_env: float = 45.0          # m/s^2: steering envelope (no steering slams at speed)

    # ---------------------------------------------------------------- learning the limits (practice)
    seg_len: float = 5.0          # m per calibration segment
    slip0: float = 0.45           # first calibration lap: steady-state slip limit (rad)
    slip_gain: float = 1.15       # next lap without a collision: x this
    slip_cap: float = 0.70
    v_top0: float = 20.0          # first calibration lap top speed
    v_top_step: float = 0.0
    v_top_step_down: float = 2.0  # top speed cut before a failed segment
    err_ok: float = 0.55          # m tracking error that still counts as "stable"
    clear_ok: float = 0.08        # m body clearance that still counts as "stable"
    slip_margin: float = 0.25     # rad: actual slip above the planned one that counts as "unstable"
    fail_back: float = 12.0       # m before a failed segment that is also slowed
    fail_factor: float = 0.85
    race_factor: float = 0.95     # race uses this share of the proven slip limit
    slip_default: float = 0.42    # no calibration available (race with an empty folder)
    v_top_default: float = 20.0

    # ---------------------------------------------------------------- reactive (no map yet)
    react_v_max: float = 8.0
    react_a_lat: float = 6.0
    react_free: float = 0.40      # cell must be this far from any hit to be used by the local path
    react_len: float = 14.0       # m, path length handed to MPPI

    # ---------------------------------------------------------------- MPPI (references of the closed loop)
    use_mppi: bool = True
    roll_dt: float = 0.025
    roll_horizon: float = 1.2     # s
    n_knots: int = 7
    k_samples: int = 160
    k_min: int = 48
    k_max: int = 400
    solve_budget: float = 0.030   # s, K adapts to stay near this
    sigma_de: float = 0.5         # m, lateral offset noise
    de_max: float = 1.2
    sigma_dv: float = 4.0         # m/s, slowing noise
    slow_frac: float = 0.3        # share of samples that try slowing down
    ess_frac: float = 0.06
    w_prog: float = 2.0
    w_err: float = 0.0
    w_clear: float = 400.0
    clear_soft: float = 0.15      # m, body clearance below which cost grows
    w_coll: float = 4000.0
    w_slip: float = 200.0
    slip_ok: float = 0.6          # rad
    slip_spin: float = 1.2        # rad: counted as a spin
    w_de: float = 4.0
    w_dde: float = 20.0
    w_dv: float = 0.5
    de_rate: float = 1.5          # m/s: how fast the lateral offset the tracker sees may change
    dv_rate: float = 15.0         # m/s^2: same for the speed offset

    # ---------------------------------------------------------------- recovery
    stuck_time: float = 1.2
    reverse_time: float = 0.9
    reverse_speed: float = -1.5
