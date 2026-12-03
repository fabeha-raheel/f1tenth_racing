"""Offline sanity test (no ROS): synthetic closed track + 2D LiDAR + bicycle car + finish line.
Runs practice then race through StageDriver.   python3 tools/offline_sim.py [--obstacles]"""
import argparse
import math
import os
import sys
import tempfile
import time

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from stage3_mppi.driver import StageDriver  # noqa: E402
from stage3_mppi.params import Params  # noqa: E402

RES = 0.05


class World:
    def __init__(self, width=2.4, obstacles=False, seed=0):
        t = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
        r = 22 + 5 * np.sin(3 * t + 0.4) + 3 * np.cos(2 * t)
        self.c = np.column_stack([r * np.cos(t), r * np.sin(t)])
        seg = np.hypot(*np.diff(np.vstack([self.c, self.c[:1]]), axis=0).T)
        self.length = seg.sum()
        self.w = width
        n = int(2 * 40 / RES)
        self.o = -40.0
        xs = self.o + (np.arange(n) + 0.5) * RES
        gx, gy = np.meshgrid(xs, xs, indexing="ij")
        d, _ = cKDTree(self.c).query(np.column_stack([gx.ravel(), gy.ravel()]), workers=-1)
        self.occ = (d > width / 2).reshape(n, n)
        self.obst = []
        if obstacles:
            rng = np.random.default_rng(seed)
            for k in (400, 1300, 2300, 3200):
                i = k
                tg = self.c[(i + 1) % 4000] - self.c[i - 1]
                tg /= np.linalg.norm(tg)
                nrm = np.array([-tg[1], tg[0]])
                pos = self.c[i] + nrm * rng.choice([-0.55, 0.55])
                self.obst.append(pos)
                m = np.hypot(gx - pos[0], gy - pos[1]) < 0.22
                self.occ |= m
        t0 = self.c[1] - self.c[-1]
        self.t0 = t0 / np.linalg.norm(t0)
        self.f0 = self.c[0]

    def occupied(self, x, y):
        ix = ((np.asarray(x) - self.o) / RES).astype(int)
        iy = ((np.asarray(y) - self.o) / RES).astype(int)
        ok = (ix >= 0) & (iy >= 0) & (ix < self.occ.shape[0]) & (iy < self.occ.shape[1])
        out = np.ones(np.shape(x), bool)
        out[ok] = self.occ[ix[ok], iy[ok]]
        return out

    def scan(self, x, y, yaw, nb=541, fov=4.71, rmax=10.0):
        ang = np.linspace(-fov / 2, fov / 2, nb)
        rr = np.arange(0.1, rmax, RES)
        px = x + rr[None, :] * np.cos(yaw + ang)[:, None]
        py = y + rr[None, :] * np.sin(yaw + ang)[:, None]
        occ = self.occupied(px, py)
        hit = occ.any(axis=1)
        first = occ.argmax(axis=1)
        r = np.where(hit, rr[first], np.inf)
        return r, ang


def run(world, mode, data_dir, max_time=300.0, laps=3, params=None, quiet=False):
    p = params or Params()
    drv = StageDriver(mode, data_dir, log=(lambda s: None) if quiet else (lambda s: print("   ", s)), params=p, threaded=False)
    # start 3 m before the finish line, facing along the track
    x, y = world.f0 - 3.0 * world.t0
    yaw = math.atan2(world.t0[1], world.t0[0])
    v = d = 0.0
    dt = 0.025
    t = 0.0
    racing = False
    lap = 0
    side_prev = None
    coll = False
    ncoll = 0
    lap_t0 = None
    lap_times = []
    wall = 0.0
    while t < max_time and lap < laps:
        r, ang = world.scan(x, y, yaw)
        drv.on_odom(x, y, yaw, v)
        w0 = time.perf_counter()
        steer, speed = drv.on_scan(r, ang, 10.0, t)
        wall = max(wall, time.perf_counter() - w0)
        # car (bicycle, steering slew 3.2 rad/s, accel 7 / decel 9)
        d += np.clip(steer - d, -3.2 * dt, 3.2 * dt)
        v += np.clip(speed - v, -9.0 * dt, 7.0 * dt)
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        yaw += v * math.tan(d) / 0.33 * dt
        t += dt
        cx = x + np.array([-0.2, 0.0, 0.2, 0.0]) * math.cos(yaw)
        cy = y + np.array([-0.2, 0.0, 0.2, 0.0]) * math.sin(yaw)
        hit = bool(world.occupied(cx + np.array([0, 0, 0, 0.0]), cy).any() or
                   world.occupied(cx - 0.155 * math.sin(yaw), cy + 0.155 * math.cos(yaw)).any() or
                   world.occupied(cx + 0.155 * math.sin(yaw), cy - 0.155 * math.cos(yaw)).any())
        if hit and not coll:
            ncoll += 1
        coll = hit
        drv.on_collision(hit)
        rel = np.array([x, y]) - world.f0
        side = float(rel @ world.t0)
        if side_prev is not None and side_prev < 0 <= side and np.linalg.norm(rel) < 3.0:
            if not racing:
                racing = True
                lap_t0 = t
                drv.on_status(True)
            else:
                lap += 1
                lap_times.append(t - lap_t0)
                lap_t0 = t
                drv.on_lap_count(lap)
        side_prev = side
        if ncoll >= 4:
            break
    return dict(laps=lap, lap_times=lap_times, collisions=ncoll, sim_time=t, max_step_ms=wall * 1000)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--obstacles", action="store_true")
    ap.add_argument("--width", type=float, default=2.4)
    a = ap.parse_args()
    world = World(width=a.width, obstacles=a.obstacles)
    print(f"track length {world.length:.0f} m, width {a.width} m")
    data = tempfile.mkdtemp()
    print("== practice ==")
    print(run(world, "practice", data, max_time=300))
    print("files:", sorted(os.listdir(data)))
    print("== race (practice files) ==")
    print(run(world, "race", data, max_time=300))
    empty = tempfile.mkdtemp()
    print("== race (empty folder) ==")
    print(run(world, "race", empty, max_time=300))
