# f1tenth_racing

## Build

```bash
source /opt/ros/jazzy/setup.bash
source ~/CIE-KFUPM-F1tenth-Autonomous-Racing-Competition/starter_ws/.venv/bin/activate
source ~/CIE-KFUPM-F1tenth-Autonomous-Racing-Competition/starter_ws/install/setup.bash
```

```bash
mkdir -p ~/controller_ws/src
```

```bash
cd ~/controller_ws/src
```

```bash
git clone https://github.com/fabeha-raheel/f1tenth_racing.git
```

```bash
cd ~/controller_ws
```

```bash
python /usr/bin/colcon build --symlink-install
```

## Start the simulator (terminal 1)

```bash
cd ~/CIE-KFUPM-F1tenth-Autonomous-Racing-Competition
```

```bash
./scripts/launch_sim.sh
```

## Run the controller (terminal 2)

Source the environment first:

```bash
source /opt/ros/jazzy/setup.bash
source ~/CIE-KFUPM-F1tenth-Autonomous-Racing-Competition/starter_ws/.venv/bin/activate
source ~/CIE-KFUPM-F1tenth-Autonomous-Racing-Competition/starter_ws/install/setup.bash
source ~/controller_ws/install/setup.bash
```

### 1. Practice round

Run **at least 3 laps**, then stop the controller with `Ctrl+C`.

```bash
mkdir -p ~/f1t_data
```

```bash
F1TENTH_MODE=practice F1TENTH_DATA_DIR=~/f1t_data ros2 run f1tenth_racing controller
```

### 2. Race

Restart the simulator (terminal 1), then:

```bash
F1TENTH_MODE=race F1TENTH_DATA_DIR=~/f1t_data ros2 run f1tenth_racing controller
```

Use the same data folder as in the practice round.
