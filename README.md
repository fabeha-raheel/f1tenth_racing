# f1tenth_racing

## Official run

| | |
|---|---|
| Package | `f1tenth_racing` |
| Entry point | `ros2 run f1tenth_racing controller` (no arguments) |
| Starts moving | within about 3 s of being started |

The practice run needs its full 3 laps: lap 1 maps the track, laps 2–3 learn the speed limits.
Files are saved to `F1TENTH_DATA_DIR` while driving.

## Build

```bash
source /opt/ros/jazzy/setup.bash
source <competition-repo>/starter_ws/install/setup.bash
colcon build --symlink-install
```

## Run

```bash
source install/setup.bash
ros2 run f1tenth_racing controller
```
