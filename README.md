# f1tenth_racing

## Official run

| | |
|---|---|
| Package | `f1tenth_racing` |
| Entry point | `ros2 run f1tenth_racing controller` (no arguments) |
| Starts moving | within about 3 s of being started |

The practice run needs its full 3 laps: lap 1 maps the track, laps 2–3 learn the speed limits.
Files are saved to `F1TENTH_DATA_DIR` while driving.

## Team

| | |
|---|---|
| Team name | The Technocrats |
| Team tag | `TCRT` |
| Team colour | `#A4161A` (deep crimson) |

## Build

```bash
source /opt/ros/jazzy/setup.bash
source <competition-repo>/starter_ws/install/setup.bash
colcon build --symlink-install
```

## Run

```bash
# Terminal-1
./stage3_practice/start_sim.sh hockenheim
```

```bash
# Terminal-2
./run_like_platform.sh practice   "ros2 run f1tenth_racing controller"
./run_like_platform.sh race   "ros2 run f1tenth_racing controller"
```

Restart the simulator (Terminal-1) before the race run.
