# f1tenth_racing

ROS 2 Jazzy (`ament_python`) controller for the CIE-KFUPM F1TENTH **Stage 3 hidden-track** challenge.

```bash
ros2 run f1tenth_racing controller        # no arguments
```

| | |
|---|---|
| Package / executable | `f1tenth_racing` / `controller` |
| Subscribes | `/scan`, `/ego_racecar/odom`, `/ego_racecar/collision` (optional), `/competition/lap_count` (log only) |
| Publishes | `/drive` (`AckermannDriveStamped`, steering in rad, speed in m/s) at 100 Hz |
| Environment | `F1TENTH_MODE=practice\|race` (default `race`), `F1TENTH_DATA_DIR` |
| Dependencies | `rclpy`, `sensor_msgs`, `nav_msgs`, `std_msgs`, `ackermann_msgs`, `python3-numpy`, `python3-scipy` |
| Maximum speed requested | `Params.v_top` = **20 m/s** (the simulator's limit). Lower `v_top` if a speed cap is announced. |

Nothing about any track is bundled. Everything the race uses is learned by this controller during
practice from `/scan` + `/ego_racecar/odom` and written to `F1TENTH_DATA_DIR`.

## How it drives

### Two control loops
| loop | rate | what |
|---|---|---|
| tracking (`Driver.step`) | 100 Hz, < 1 ms | **gain-scheduled LQR** steering on the dynamic single-track error model + **jerk-limited** speed control along the planned speed profile |
| planning (`Driver.plan`) | 20 Hz, own thread | LiDAR distance field, mapping, LiDAR path while mapping, **MPPI** with the nonlinear dynamic model |

* **LQR** (`lqr.py`): error state = lateral offset, heading, slip angle, yaw rate, actual steering
  angle, previous command (one period of delay). Gains come from the discrete Riccati equation on a
  grid of speed × longitudinal acceleration, because braking changes the dynamics (load transfer
  makes the car oversteer and, at speed, unstable). A steering-rate cost `(u − u_prev)²` keeps the
  steering smooth and inside the servo's 3.2 rad/s. Steady-turn feed-forward on the curvature just
  ahead, and a steering envelope (never more steering than a steady turn at `ay_env` needs at the
  current speed) prevents spin-inducing slams at high speed.
* **Speed** (`tracker.py`): acceleration feed-forward from the speed profile + P on the speed error,
  limited to `jerk` m/s³ (smooth braking and acceleration). It is turned into the speed command that
  makes the simulator's P speed servo produce exactly that acceleration (`v + a/4.755` accelerating,
  `v + a/19.02` braking), and never overshoots the planned speed.
* **MPPI** (`mppi.py`): samples smooth lateral-offset and slow-down profiles (knots over 1.2 s).
  Each rollout simulates the **closed loop** (the same LQR + speed control) on the nonlinear model at
  25 ms. Costs: collision with the map or live LiDAR returns, low clearance, slip angle (spin
  warning), offsets, minus progress. With nothing in the way the best plan is "no offset", and the car
  follows the raceline. MPPI shifts the line or slows down when the LiDAR or its own prediction says so.
  The car never sees sampling noise, so the driving is smooth.

### Practice (`F1TENTH_MODE=practice`)
1. **Mapping lap.** The car drives from the LiDAR alone: a clearance-weighted shortest path
   (Dijkstra) through the free space it can see, at up to 8 m/s. Targets near track it has already
   driven are avoided, so it never turns back. Every scan goes into a global occupancy grid
   (0.08 m, hit/free counters) using odometry.
2. **Loop closure.** When the car crosses its own start gate after 60 m or more, a background thread builds
   the track:
   * **map → free space**: observed-free cells not near a LiDAR hit, connected to the driven path.
   * **centerline + widths**: the driven loop is repeatedly moved to the middle between the walls
     measured along its normals on the map. The result is a smoothed centerline with left/right widths.
   * **raceline**: minimum-curvature offsets from the centerline (plus a small length term), kept
     `wall_margin` away from the walls. It is solved as a box-constrained QP with ADMM (≈0.3 s for a 450 m track).
   * **speed profile** (see below).
3. **Calibration laps.** The car races the raceline while testing how hard it can corner. The
   limit is the car's **slip angle**. Every 5 m segment records its worst tracking error, smallest body
   clearance (map and LiDAR), largest actual slip and any collision. A segment that stays within
   limits is *proven* at that slip. A segment that does not is capped, along with the 12 m before it where braking
   starts. The next lap raises the slip limit ×1.15 (0.45 → 0.52 → 0.60 rad).
4. Files written: `track.npz` (map, centerline, widths, raceline), `calib.json` (per-segment
   proven limits), plus human-readable `centerline.csv`, `raceline.csv`, `map.pgm` + `map.yaml`.
   A later practice run that finds these files continues calibrating instead of mapping again.

### Race (`F1TENTH_MODE=race`)
Loads the practice files (read-only) and races from the first scan. Each segment uses 95 %
(`race_factor`) of the slip limit it proved in practice. The car knows every corner in advance from
the speed profile: it brakes before corners and runs at top speed on straights. Live LiDAR costs in
MPPI handle anything that is not in the map (obstacles).

* **Empty or unreadable data folder:** it maps on lap 1 like practice, then races with the default
  slip limit (`slip_default`).
* **Map does not match the LiDAR** (fewer than half the returns on known walls for 20 checks): it
  discards the map and maps again.
* **Stuck for 1.2 s:** reverses briefly, then carries on.

## Vehicle model (the simulator's, exactly)
The competition simulator (`f1tenth_gym` dev-jax `ec3b1a4`, `f1tenth_gym_ros` `2c01981`) uses the
single-track dynamic model with **linear tyres** and these servos. All of them are reproduced in `vehicle.py`:

| | value |
|---|---|
| mass, yaw inertia | 3.74 kg, 0.04712 kg m² |
| lf, lr, CoG height | 0.15875, 0.17145, 0.074 m |
| μ, C_Sf, C_Sr | 1.0489, 4.718, 5.4562 |
| steering | ±0.4189 rad, P servo gain 38.2 1/s, rate ≤ 3.2 rad/s |
| speed | P servo: 4.755 1/s accelerating, 19.02 1/s braking, \|a\| ≤ 9.51, drive force falls off above 7.319 m/s |
| odometry | rear-axle pose, CoG velocity (vx, vy) and yaw rate; LiDAR 0.275 m ahead of the rear axle |

The lateral (β, r) dynamics are integrated with implicit Euler in the MPPI rollouts. That is
stable at any step and exact in steady state. The servos are integrated exactly, including the saturated phase.

What this model means for racing:
* **No friction limit.** Linear tyres never saturate, so cornering is limited by the steering
  angle (with understeer, K_us = 0.0028 rad per m/s²), how fast the steering can change, and the
  **slip angle**. Slip grows by ~0.017 rad per m/s² of lateral acceleration, and building too much of it on
  corner entry at speed spins the car.
* **Braking destabilises the car.** Braking moves load to the front axle, and the linear model becomes
  oversteering, divergent at speed. The 100 Hz LQR is scheduled on acceleration and stabilises it, so
  the car brakes at up to 7.5 m/s² from 20 m/s.

## Speed profile
`speed.py`, per raceline point, the lowest of:
* steady-state slip ≤ the segment's slip limit, and slip build-up rate ≤ `slip_rate_use` (turn-in)
* steering angle ≤ `steer_use`, steering rate ≤ `steer_rate_use`
* lateral acceleration ≤ `a_lat_max`, top speed `v_top`

Then a minimum over ±`plan_smooth_m` (no short burst of acceleration between two corners), then
forward (acceleration, falling above v_switch) and backward (braking) passes around the closed loop.

## Files
```
f1tenth_racing/
  controller.py   ROS node (100 Hz timer + planner)   driver.py      state machine, both loops (ROS-free)
  params.py       every number                        vehicle.py     dynamic single-track model
  mppi.py         MPPI over the closed loop           speed.py       speed profile
  lqr.py          gain-scheduled LQR                  tracker.py     reference errors, steering, speed
  mapping.py      global map, loop closure            track.py       centerline, widths, raceline, Track
  calibration.py  per-segment limit learning          reactive.py    LiDAR path for the mapping lap
  lidar.py        local LiDAR distance field          raster.py      raster + path-field lookups
tools/
  sim_harness.py  run practice / race / race-empty against the real simulator offline (no ROS)
  gymenv.py       builds the simulator exactly like gym_bridge.py
  plot_track.py   render a data folder (map, centerline, raceline coloured by speed)
```

## Testing
On the platform, use `stage3_practice/run_like_platform.sh`:
```bash
./run_like_platform.sh practice   "ros2 run f1tenth_racing controller"
./run_like_platform.sh race       "ros2 run f1tenth_racing controller"
./run_like_platform.sh race-empty "ros2 run f1tenth_racing controller"
```
Offline (no ROS), with the pinned `f1tenth_gym` installed in a venv:
```bash
python3 tools/sim_harness.py --track ../stage3_practice/tracks/monza --run practice race race-empty
python3 tools/plot_track.py /tmp/f1t_harness/monza
```

## Results in the simulator (offline harness, pinned simulator, practice tracks)
Practice = mapping lap + 2 calibration laps, then official runs. Lap times in s, 3-lap totals:

| track | practice laps | race with practice files | race, empty folder |
|---|---|---|---|
| hockenheim (360 m) | 58.9 / 29.3 / 28.1 | 29.0 / 28.4 / 28.4 = **85.7 s**, 0 coll. | 117.8 s, 0 coll. |
| zandvoort (388 m) | 64.1 / 28.5 / 27.0 | 28.0 / 27.3 / 27.3 = **82.6 s**, 0 coll. | 122.7 s, 0 coll. |
| monza (446 m) | 66.9 / 30.1 / 29.0 | 29.8 / 29.2 / 29.2 = **88.1 s**, 0 coll. | 126.3 s, 0 coll. |

Repeatability: 12 races over the 3 tracks (half from a start pose a third of the way round the
lap): **0/12 with a collision, mean 3-lap total 85.1 s**, spread under 0.7 s per track. The
previous controller (MPPI directly on steering/speed, 40 Hz) averaged 118.9 s in the same test.

![Monza lap: previous vs new controller](docs/old_vs_new_monza.png)

Same Monza lap, previous controller vs this one: long clean acceleration and braking ramps, and
steering without the overshoot rebounds at corner exits. At a 26 % faster pace, steering activity
(RMS of the command minus its 0.3 s average) is 13.4 vs 10.8 mrad and the 95th-percentile jerk 25
vs 24 m/s³. At the previous controller's pace the new one steers more smoothly (9.6 mrad).

Top speed is 20 m/s (the simulator's limit), average ~14.5 m/s. With the 20 m/s cap, these tracks
cannot go much below ~20–23 s per lap even with unlimited cornering.

## Tuning
Everything is in `f1tenth_racing/params.py`. Start with:
* `v_top` (speed cap), `wall_margin` (raceline distance from walls)
* `slip0`, `slip_gain`, `slip_cap` (how aggressively practice probes), `race_factor`
* `slip_default` (race without practice files)
* `plan_smooth_m`, `jerk` (smoothness of the speed through corners)
* `lqr_q`, `lqr_r`, `lqr_r_rate` (tracking stiffness vs steering smoothness)
* `react_v_max`, `react_a_lat` (mapping lap speed)
