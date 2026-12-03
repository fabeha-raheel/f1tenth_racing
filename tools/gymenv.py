"""Create the competition simulator offline (same config as f1tenth_gym_ros/gym_bridge.py @ 2c01981).
Needs the pinned f1tenth_gym installed (pip install -e <f1tenth_gym @ ec3b1a4>). Not used by the package."""
import os
import pathlib
import warnings

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np  # noqa: E402

from f1tenth_gym.envs import F110Env  # noqa: E402
from f1tenth_gym.envs.env_config import (EnvConfig, ControlConfig, SimulationConfig,  # noqa: E402
                                         ObservationConfig, ResetConfig, LoopCounterMode)
from f1tenth_gym.envs.action import LongitudinalActionType, SteerActionType  # noqa: E402
from f1tenth_gym.envs.dynamic_models import DynamicModel, get_f1tenth_vehicle_parameters  # noqa: E402
from f1tenth_gym.envs.integrators import IntegratorType  # noqa: E402
from f1tenth_gym.envs.lidar import LiDARConfig  # noqa: E402
from f1tenth_gym.envs.observation import ObservationType  # noqa: E402
from f1tenth_gym.envs.reset import ResetStrategy  # noqa: E402
from f1tenth_gym.envs.track import Track  # noqa: E402


def read_env(track_dir):
    out = {}
    for line in open(os.path.join(track_dir, "track.env")):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k] = float(v)
    return out


class Sim:
    """Ego car only. Poses in/out are base_link (rear axle) like the ROS bridge."""

    def __init__(self, track_dir, start=None):
        name = pathlib.Path(track_dir).name
        yaml_path = pathlib.Path(track_dir) / f"{name}.yaml"
        self.params = get_f1tenth_vehicle_parameters()
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            track = Track.from_track_path(yaml_path, track_scale=1.0)
        lidar = LiDARConfig(enabled=True, num_beams=819, range_min=0.05, range_max=25.0,
                            angle_min=np.deg2rad(-135.0), angle_max=np.deg2rad(135.0),
                            noise_std=0.01, base_link_to_lidar_tf=(0.275, 0.0, 0.0))
        self.lidar = lidar
        sim_cfg = SimulationConfig(timestep=0.01, integrator_timestep=0.01, integrator=IntegratorType.RK4,
                                   dynamics_model=DynamicModel.ST, loop_counter=LoopCounterMode.FRENET_BASED,
                                   compute_frenet_frame=True, max_laps=None, count_partial_first_lap=False)
        cfg = EnvConfig(map_name=track, map_scale=1.0, params=self.params, num_agents=1,
                        control_config=ControlConfig(longitudinal_mode=LongitudinalActionType.SPEED,
                                                     steering_mode=SteerActionType.STEERING_ANGLE),
                        simulation_config=sim_cfg, observation_config=ObservationConfig(type=ObservationType.DEFAULT),
                        reset_config=ResetConfig(strategy=ResetStrategy.MAP_RANDOM_STATIC),
                        lidar_config=lidar, render_enabled=False)
        self.env = F110Env(config=cfg, render_mode=None)
        e = read_env(track_dir)
        self.track_env = e
        if start is None:
            start = (e["START_X"], e["START_Y"], e["START_THETA"])
        self.reset(start)
        n = lidar.num_beams
        self.angles = lidar.angle_min + np.arange(n) * lidar.angle_increment

    def reset(self, pose):
        lr = float(self.params.lr)
        cog = [pose[0] + lr * np.cos(pose[2]), pose[1] + lr * np.sin(pose[2]), pose[2]]
        self.env.reset(options={"poses": np.array([cog])})
        self.t = 0.0

    def step(self, steer, speed):
        steer = float(np.clip(steer, self.params.s_min, self.params.s_max))
        self.env.step(np.array([[steer, speed]]))
        self.t += 0.01

    def state(self):
        st = self.env.unwrapped.sim.state
        p = st.poses[0]
        std = st.standard_state[0]
        lr = float(self.params.lr)
        x, y, yaw = float(p[0]) - lr * np.cos(p[2]), float(p[1]) - lr * np.sin(p[2]), float(p[2])
        v, beta, r = float(std[3]), float(std[6]), float(std[5])
        return dict(x=x, y=y, yaw=yaw, vx=v * np.cos(beta), vy=v * np.sin(beta), r=r, delta=float(std[2]),
                    v=v, scan=np.asarray(st.scans[0], dtype=float), collision=bool(st.collisions[0]))

    def lap_time(self):
        return float(self.env.unwrapped.lap_times[0])

    def lap_count(self):
        try:
            return int(self.env.unwrapped.lap_counts[0])
        except Exception:
            return -1
