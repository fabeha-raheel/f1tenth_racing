"""All tunable numbers in one place. Defaults are the race settings (no arguments are allowed)."""
from dataclasses import dataclass


@dataclass
class Params:
    # ---- vehicle (F1TENTH gym defaults; adjust if the simulator differs) ----
    wheelbase: float = 0.33
    steer_max: float = 0.40          # rad
    steer_rate: float = 3.0          # rad/s, assumed steering slew limit in the model
    circle_offsets: tuple = (-0.18, 0.0, 0.18)   # collision circles along the car axis (m)
    car_radius: float = 0.18         # circle radius (half width 0.155 + small safety)

    # ---- speeds ----
    v_max: float = 12.0              # hard cap on the commanded speed (straights in race mode)
    v_max_legacy: float = 8.0        # top speed stored in the CSV profile (used only if speed_planner=False)
    v_react_practice: float = 3.5    # speed cap while learning the track
    v_react_race: float = 4.5        # speed cap of the reactive fallback in the official run
    a_acc: float = 4.0               # MPPI model: speed-command following, up
    a_dec: float = 6.0               # MPPI model: down
    a_lat: float = 4.5               # lateral accel used by the raceline speed profile at scale 1.0
    a_lat_react: float = 3.0         # same, for the reactive path
    prof_a_acc: float = 3.5
    prof_a_dec: float = 5.0
    a_lat_mppi: float = 9.0          # MPPI penalises lateral accel above this

    # ---- local costmap ----
    grid_res: float = 0.10
    grid_x: tuple = (-1.5, 10.0)
    grid_y: tuple = (-5.5, 5.5)
    esdf_max: float = 3.0

    # ---- MPPI ----
    horizon_steps: int = 20
    dt: float = 0.10
    k_init: int = 300
    k_min: int = 96
    k_max: int = 900
    solve_budget: float = 0.020      # s; K is adapted to stay near this
    sigma_steer: float = 0.20
    sigma_v: float = 0.9
    noise_corr: float = 0.7
    ess_frac: float = 0.05
    w_path: float = 6.0
    w_head: float = 1.5
    w_speed: float = 1.0
    w_prog: float = 1.5
    w_clear: float = 30.0
    clear_margin: float = 0.25
    w_coll: float = 400.0
    w_coll_t: float = 25.0
    w_lat: float = 0.8
    w_steer: float = 0.3
    w_dsteer: float = 4.0
    w_dv: float = 0.05
    ref_points: int = 40             # reference points taken from the saved line
    ref_stride: int = 2              # every 2nd line point (0.5 m) -> 20 m of reference

    # ---- reactive ridge path (LiDAR only) ----
    ridge_n: int = 18
    ridge_step: float = 0.40
    ridge_free: float = 0.32

    # ---- track learning / raceline ----
    line_ds: float = 0.25
    line_smooth_sigma: float = 3.0
    line_margin: float = 0.45        # distance kept from the walls by the optimised line
    line_max_off: float = 2.0
    line_iters: int = 3000
    line_lost_dist: float = 1.8      # farther than this from the line -> reactive
    first_scale: float = 0.75
    scale_up: float = 1.12
    scale_down: float = 0.85
    default_race_scale: float = 0.70

    # ---- tracker used on the saved line: "mppi", "stanley" or "hybrid" (Stanley, MPPI when the arc ahead is blocked)
    tracker: str = "hybrid"
    stanley_k: float = 2.0
    stanley_soft: float = 1.0
    stanley_ff: float = 1.0
    blocked_margin: float = 0.6      # hybrid: MPPI takes over if free arc < v^2/(2*4) + this

    # ---- race speed planner (speedplan.py): curvature profile along the saved line ----
    speed_planner: bool = True       # False -> old behaviour (CSV speeds x scale, arc-based gate)
    v_max_line: float = 12.0         # top speed on straights of the saved line
    plan_a_acc: float = 6.0          # profile forward pass (car can do ~7-9)
    plan_a_dec: float = 6.0          # profile backward pass = how early braking starts (car ~9)
    plan_fric_floor: float = 0.3     # min share of a_acc/a_dec left while cornering at the limit
    plan_kappa_span: float = 1.0     # m, curvature measured over this chord
    plan_kappa_smooth: float = 1.0   # m, gaussian smoothing of the curvature
    plan_v_min: float = 1.5
    plan_latency: float = 0.15       # s, look this far ahead on the profile (sensor + actuator lag)
    plan_line_clear: float = 0.25    # LiDAR hit closer than this to the line ahead -> line blocked there
    plan_check_dist: float = 25.0    # m of line checked against the LiDAR
    plan_brake: float = 6.0          # decel assumed by the LiDAR stopping-distance cap
    plan_stop_margin: float = 0.8    # m kept in front of a LiDAR obstacle on the line
    plan_near_dist: float = 3.0      # near-field constant-steering arc check (m)
    steer_latency: float = 0.10      # s, Stanley steers for the pose predicted this far ahead
    yaw_damp: float = 0.08           # rad of steering per rad/s of yaw-rate error (high-speed stability)
    mppi_max_v: float = 4.0          # MPPI may take over from Stanley only below this speed
    plan_arc_check_dist: float = 0.35  # m off the line before the constant-steering arc caps the speed
    plan_cte_slow: float = 0.4       # m off the line before the speed is reduced (down to 60 %)

    # ---- LiDAR wall guard / centering (any line following) ----
    wall_safe: float = 0.45          # m from car centre to a side wall below which the car is pushed away
    wall_k: float = 1.2              # rad of steering per m of intrusion
    wall_look: float = 0.8           # m of side wall checked ahead of the car, + 0.35 s * v
    wall_slow: float = 1.5           # speed drops by this fraction per m of intrusion (min 50 %)

    # ---- rejoin: after a collision / reversing / big heading error, drive the LiDAR centre path ----
    rejoin_v: float = 3.0            # speed cap while rejoining
    rejoin_he: float = 0.8           # rad heading error to the line that starts a rejoin
    rejoin_max_v: float = 4.5        # rejoin (MPPI) only starts below this speed
    unsettled_he: float = 0.35       # rad heading error above which the line tracker starts braking
    rejoin_ok_he: float = 0.3        # rad, and
    rejoin_ok_dist: float = 0.5      # m: back on the line -> leave rejoin (after rejoin_hold s)
    rejoin_hold: float = 0.4
    rejoin_max: float = 6.0          # s, give up rejoining and try the line again

    # ---- crash spots: slow down only there (race and practice), remembered from practice ----
    zone_factor: float = 0.8         # grip factor per crash at a spot (speed there x ~0.9)
    zone_min: float = 0.55           # never below this grip factor
    zone_back: float = 25.0          # m before the crash spot that get the lower grip
    zone_fwd: float = 5.0            # m after it
    global_cut_after: int = 3        # race: from the 3rd crash on, also lower the whole-lap corner speed
    global_cut: float = 0.93
    calib_incidents_ok: int = 1      # practice lap still counts for calibration with this many crashes

    # ---- reverse recovery ----
    rev_stuck_time: float = 1.0      # s at standstill before reversing
    rev_time: float = 0.8            # s of reversing, + rev_time_step per repeat at the same spot
    rev_time_step: float = 0.4
    rev_same_spot: float = 1.2       # m: a new reverse this close to the last one counts as a repeat
