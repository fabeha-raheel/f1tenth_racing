# stage3_mppi

## Official run
- Package: `stage3_mppi`
- Entry point: `ros2 run stage3_mppi controller` (no arguments)
- Start: publishes a drive command with the first scan (and a 1 m/s watchdog if no scan arrives), so the car moves within about 1 s.

## What it does
- **Practice** (`F1TENTH_MODE=practice`): lap 0 is driven reactively from LiDAR (MPPI along a free-space ridge path) while the path and the free space left/right are recorded. At lap_count 1 it saves `line_safe.csv`, then (background thread) `line_opt.csv`. Laps 2-3 follow the lines at rising speed scale and `calib.json` stores the best collision-free scale and line.
- **Official run** (`F1TENTH_MODE=race`): loads the files from `F1TENTH_DATA_DIR`, follows the line with MPPI plus a live LiDAR collision/clearance cost. Empty or unreadable folder -> reactive driving.
- Stuck for 1.5 s -> short reverse. After a collision the speed is cut and recovers.
- Only `F1TENTH_DATA_DIR` (practice) is written (`line_safe.csv`, `line_opt.csv`, `calib.json`, `crash_spots.json`). No map, no bundled track data, no downloads, no `/map`.

## Reactive path (lap 0 and fallback, `reactive.py`)
Shortest clearance-weighted path (Dijkstra on a 0.2 m copy of the local costmap) through the free space the
LiDAR actually saw, to the farthest reachable cell. It turns into sharp 90-degree corners instead of walking
into the outer wall. The old greedy ridge walk (now refusing to step through walls) is the fallback.

## Wall safety and collision recovery (any line following)
- **Wall guard (LiDAR centering):** side walls within `wall_look` + 0.35 s of travel are measured from the scan.
  Closer than `wall_safe` on one side -> steering is pushed away (`wall_k` rad per m) and speed drops;
  walls close on both sides -> steer to the middle. Inactive when both walls are far, so it costs no lap time.
- **Rejoin:** after a collision, a reverse, or a heading error above `rejoin_he`, the car follows the LiDAR
  centre path (biased towards the saved line's direction) at `rejoin_v` until it is within `rejoin_ok_dist`
  and `rejoin_ok_he` of the line, then hands back to the speed planner.
- **Contact = stop pushing:** any collision (or a collision flag still set, up to 4 s) starts the reverse
  sequence at once, at any speed: brake, back out straight, then turn. Driving on while touching the wall
  is what turned one contact into a burst of collisions.
- **MPPI hand-over:** with the speed planner, MPPI takes over from Stanley only when the LiDAR shows the line
  itself blocked and the car is below `mppi_max_v`; at speed the car brakes on the line instead.
- **Reverse recovery:** also starts after `rev_stuck_time` s stuck.
  Backs out straight first, then swings the nose towards the line direction. Repeats at the same spot
  alternate: steer, straight and longer, other way, straight and longer.
- **High-speed stability:** Stanley steers for the pose predicted `steer_latency` s ahead and damps the
  yaw-rate error (`yaw_damp`); with a heading error above `unsettled_he` it brakes instead of handing a fast
  car to MPPI (rejoin only starts below `rejoin_max_v`).
- **Crash spots:** each crash (at most one per 2 s) slows only the stretch `zone_back` m before to `zone_fwd` m
  after it (grip x`zone_factor`, floor `zone_min`). Practice writes them to `crash_spots.json` in
  `F1TENTH_DATA_DIR`; the race loads them. From the `global_cut_after`-th race crash on, the whole-lap
  corner speed is also cut by `global_cut`. A practice lap with up to `calib_incidents_ok` crash still counts
  for calibration (its spot is slowed instead).

## Race speed planner (`stage3_mppi/speedplan.py`, on by default)
Drives like a racer who has memorised the track: full speed on straights, brakes early for corners.
- **Profile (built once at start-up, ~3 ms):** curvature of the saved line over a 1 m chord -> corner speed
  `sqrt(a_lat * scale^2 / |kappa|)` capped at `v_max_line` -> forward pass (acceleration) and backward pass
  (braking), both around the closed loop, with a friction ellipse so less braking/accel is assumed mid-corner.
  The calibrated practice `scale` now scales corner grip only; straights always reach `v_max_line`.
  Speeds stored in the CSV are ignored (geometry only).
- **Lookup (every scan):** nearest waypoint of the car + `v * plan_latency` ahead -> profile speed.
  Because the backward pass is in the profile, braking starts as far before a corner as needed.
- **LiDAR safety:** the next `plan_check_dist` m of the line are checked against the scan; a hit within
  `plan_line_clear` of the line caps the speed to stop `plan_stop_margin` before it. The free distance is
  never larger than the LiDAR range. A short constant-steering arc check (`plan_near_dist`) guards the near field.
- **Fallbacks kept:** line or near arc blocked -> MPPI on the line with the profile speeds (capped by the
  LiDAR stopping speed); off the line / no files -> reactive ridge MPPI; stuck -> reverse; collision -> speed cut.
- Used for practice laps 1-3 as well, so calibration tests the same driving as the race.
- `speed_planner = False` restores the old behaviour.

Main knobs: `v_max_line`, `a_lat`, `plan_a_dec`, `plan_latency`, `plan_brake`.

## Trackers
`params.tracker`: `hybrid` (default) = Stanley with curvature feed-forward on the saved line, MPPI takes over when the LiDAR shows the arc ahead is blocked; `stanley`; `mppi`. Practice calibrates with the same tracker. The fastest collision-free practice lap decides which saved line (`safe`/`opt`) and speed scale the official run uses.

## Tuning
All numbers are in `stage3_mppi/params.py`. Check first: `tracker`, `stanley_k`, `steer_max`, `wheelbase`, `v_max`, `v_max_line`, `a_lat`, `plan_a_dec`, `line_margin`, `car_radius`.

## Offline test (no ROS)
`python3 tools/offline_sim.py --obstacles`
