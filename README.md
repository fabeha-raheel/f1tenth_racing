# f1tenth_racing

ROS 2 Jazzy (`ament_python`) controller for the CIE-KFUPM F1TENTH **Stage 3 hidden-track** challenge.

```bash
ros2 run f1tenth_racing controller        # no arguments
```

| | |
|---|---|
| Package / executable | `f1tenth_racing` / `controller` |
| Subscribes | `/scan`, `/ego_racecar/odom`, `/ego_racecar/collision` (optional), `/competition/lap_count` (log only) |
| Publishes | `/drive` (`AckermannDriveStamped`, steering in rad, speed in m/s) at 40 Hz |
| Environment | `F1TENTH_MODE=practice\|race` (default `race`), `F1TENTH_DATA_DIR` |
| Dependencies | `rclpy`, `sensor_msgs`, `nav_msgs`, `std_msgs`, `ackermann_msgs`, `python3-numpy`, `python3-scipy` |
| Maximum speed requested | `Params.v_top` = **20 m/s** (the simulator's limit). Practice raises the top speed lap by lap from `v_top0` = 14 m/s; the race uses what practice proved. Lower `v_top` if a speed cap is announced. |

Nothing about any track is bundled. Everything the race uses is learned by this controller during
practice from `/scan` + `/ego_racecar/odom` and written to `F1TENTH_DATA_DIR`.

## How it drives

### Practice (`F1TENTH_MODE=practice`)
1. **Mapping lap.** The car drives from the LiDAR alone: a clearance-weighted shortest path
   (Dijkstra) through the free space it can see, tracked by MPPI at up to 6 m/s. Every scan is
   added to a global occupancy grid (0.08 m, hit/free counters) using odometry.
2. **Loop closure.** When the car crosses its own start gate after 60 m or more, a background thread builds
   the track:
   * **map → free space**: observed-free cells not near a LiDAR hit, connected to the driven path.
   * **centerline + widths**: the driven loop is repeatedly moved to the middle between the walls
     measured along its normals on the map. The result is a smoothed centerline with left/right widths.
   * **raceline**: minimum-curvature offsets from the centerline (plus a small length term), kept
     `wall_margin` away from the walls. It is solved as a box-constrained QP with ADMM (≈0.3 s for a 450 m track).
   * **speed profile** (see below).
3. **Calibration laps.** The car races the raceline while testing how fast it can go. Each lap uses a
   lateral-acceleration limit and a top speed. Every 5 m segment records its worst tracking error,
   smallest body clearance (map and LiDAR), largest slip angle, and any collision. A segment that stays within
   limits is *proven* at that level. A segment that does not is capped, along with the 12 m before it where braking
   starts. Top speed is learned per segment the same way. The next lap raises the level (×1.2 lateral
   accel, +2 m/s top speed).
4. Files written: `track.npz` (map, centerline, widths, raceline), `calib.json` (per-segment
   proven limits), plus human-readable `centerline.csv`, `raceline.csv`, `map.pgm` + `map.yaml`.
   A later practice run that finds these files continues calibrating instead of mapping again.

### Race (`F1TENTH_MODE=race`)
Loads the practice files (read-only) and races from the first scan. Each segment uses 92 %
(`race_factor`) of the lateral acceleration and top speed it proved stable in practice. The car knows every
corner in advance from the speed profile: it brakes before corners and runs at top speed on
straights. Live LiDAR costs in MPPI handle anything that is not in the map (obstacles).

* **Empty or unreadable data folder:** it maps on lap 1 like practice, then races with default
  limits (`a_lat_default`, `v_top_default`).
* **Map does not match the LiDAR** (fewer than half the returns on known walls for 10 checks): it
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

MPPI integrates the lateral (β, r) dynamics with implicit Euler. That is stable at the 50 ms MPPI step and exact
in steady state. The servos are integrated exactly, including the saturated phase.

Two properties of this model drive the design:
* **No friction limit.** Linear tyres never saturate, so cornering speed is limited by the steering
  angle (with understeer, K_us = 0.0028 rad per m/s²), by how fast the steering can change, and by
  what practice proves stable. It is not limited by a friction circle.
* **Braking destabilises the car.** Braking moves load to the front axle and the linear model becomes
  oversteering. Above ≈4 m/s² of braking at 10+ m/s the lateral dynamics diverge, and the simulator car
  spins. So the controller **never commands more braking than keeps the lateral eigenvalues below
  `brake_growth`**: the speed command is floored at `v − a_stable(v)/19.02`. The speed plan brakes with only
  `plan_brake_frac` of that, leaving the rest as reserve.

## MPPI
`mppi.py`: 30 steps × 50 ms (1.5 s), about 400–1000 samples (adapted to a 17 ms budget), numpy only.
* Half the samples are open-loop (warm start + correlated noise). The other half come from a pure-pursuit policy
  on the raceline with understeer feed-forward plus noise. The update is the weighted mean of the controls
  actually applied.
* Cost: offset from the raceline, heading, speed against the profile (over-speed weighted more),
  clearance from the map distance field and the live LiDAR distance field (three body circles),
  slip angle, steering rate, minus progress. Hitting something ends a sample's progress.
* All lookups (nearest centerline point, clearance) are O(1) raster lookups, precomputed with a
  Euclidean distance transform.

## Speed profile
`speed.py`, per raceline point: `min(sqrt(a_lat(s)/|κ|), steering-angle limit, steering-rate limit, v_top)`,
then forward (acceleration, falling above v_switch) and backward (stable braking) passes around the closed
loop.

## Files
```
f1tenth_racing/
  controller.py   ROS node (timer at 40 Hz)          driver.py      state machine (ROS-free)
  params.py       every number                        vehicle.py     dynamic single-track model
  mppi.py         MPPI                                speed.py       speed profile, stable braking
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
Practice = mapping lap + 2 calibration laps, then official runs. 3-lap totals, collisions:

| track | practice laps (s) | race with practice files | race, empty folder |
|---|---|---|---|
| hockenheim (360 m) | 68.8 / 39.4 / 38.0, 0 coll. | 114.1 s, 0 | 152.8 s, 0 |
| zandvoort (388 m) | 75.0 / 40.5 / 39.3, 0 coll. | 120.4 s, 0 | 163.0 s, 0 |
| monza (446 m) | 82.7 / 41.3 / 36.0, 0 coll. | 115.1 s, 0 | 170.1 s, 0 |

Repeatability (12 races over the 3 tracks, half from a start pose a third of the way round the
lap): `race_factor` 0.92 → 0/12 with a collision, mean 118.9 s; 0.95 → 1/12, mean 117.1 s;
0.97 → 2/9. Averages ~10 m/s, peaks ~16 m/s.

## Tuning
Everything is in `f1tenth_racing/params.py`. Start with:
* `v_top` (speed cap), `wall_margin` (raceline distance from walls)
* `a_lat0`, `v_top0`, `a_lat_gain`, `v_top_step` (how aggressively practice probes)
* `race_factor` (share of the proven limits the race uses; 0.95 is ~1.5 % faster but less reliable)
* `brake_growth`, `plan_brake_frac` (braking stability margin)
* `a_lat_default`, `v_top_default` (race without practice files)
