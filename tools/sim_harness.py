#!/usr/bin/env python3
"""Run the controller (ROS-free Driver) against the competition simulator offline, like the platform:
practice (writable data folder), race (practice files), race-empty (no files).

    pip install -e <f1tenth_gym checkout at ec3b1a4>     # once, in a venv
    HARNESS_OUT=<folder> python3 tools/sim_harness.py --track <stage3_practice>/tracks/monza --run practice race race-empty

The car starts at the track's START pose; a run ends after 3 timed laps, a 300 s cap, or --max-time.
"""
import argparse
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import gymenv  # noqa: E402
import f1tenth_racing.driver as _drv  # noqa: E402
from f1tenth_racing.driver import Driver  # noqa: E402

# HARNESS_PARAMS='{"race_factor": 0.9}' overrides Params fields for experiments
if os.environ.get("HARNESS_PARAMS"):
    import json
    _over = json.loads(os.environ["HARNESS_PARAMS"])
    _Params = _drv.Params

    def _patched(*a, **k):
        q = _Params(*a, **k)
        for kk, vv in _over.items():
            setattr(q, kk, vv)
        return q
    _drv.Params = _patched


def run(track_dir, mode, data_dir, max_time=300.0, laps=3, verbose=True, trace=None, start=None,
        plan_every=5, plan_delay=0.03, fast_delay=1):
    """Like the platform: physics at 100 Hz; the 100 Hz tracking loop sees the state after each
    step and its command acts fast_delay steps later; the planning loop runs every plan_every steps
    and its result becomes usable plan_delay s later."""
    sim = gymenv.Sim(track_dir, start=start)
    drv = Driver(mode, data_dir, log=lambda s: verbose and print(f"[{sim.t:7.2f}] {s}"), threaded=False)
    pending = []                 # (apply_step, steer, speed)
    steer, speed = 0.0, 0.0
    step = 0
    lap_prev = 0
    lap_marks = []
    coll = 0
    in_coll = False
    t_fast, t_plan = [], []
    vmax = 0.0
    while sim.t < max_time:
        st = sim.state()
        drv.on_odom(st["x"], st["y"], st["yaw"], st["vx"], st["vy"], st["r"], sim.t)
        if step % 2 == 0:
            drv.on_scan(st["scan"], sim.angles, 25.0, sim.t)
        drv.on_collision(st["collision"])
        if step % plan_every == 0:
            t0 = time.perf_counter()
            drv.plan(sim.t, plan_delay)
            t_plan.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        cmd = drv.step(sim.t)
        t_fast.append(time.perf_counter() - t0)
        pending.append((step + fast_delay, cmd[0], cmd[1]))
        if trace is not None:
            trace.append((sim.t, st["x"], st["y"], st["v"], cmd[0], cmd[1], drv.info.get("err", 0.0),
                          drv.info.get("vref", 0.0), drv.state == "RACE", float(np.arctan2(st["vy"], st["vx"])),
                          float(st["collision"]), drv.info.get("clr", 9.0), drv.a_cmd, drv.info.get("de", 0.0),
                          drv.info.get("dv", 0.0)))
        while pending and pending[0][0] <= step:
            _, steer, speed = pending.pop(0)
        sim.step(steer, speed)
        step += 1
        vmax = max(vmax, st["v"])
        if st["collision"] and not in_coll:
            coll += 1
            if verbose:
                print(f"[{sim.t:7.2f}] *** COLLISION at ({st['x']:.1f}, {st['y']:.1f}) v={st['v']:.1f}")
        in_coll = st["collision"]
        lc = sim.lap_count()
        if lc > lap_prev:
            lap_marks.append(sim.lap_time())
            lap_prev = lc
            if verbose:
                print(f"[{sim.t:7.2f}] === official lap {lc} ({lap_marks[-1]:.2f} s)")
            if lc >= laps:
                break
    times = lap_marks
    return dict(mode=mode, laps=lap_prev, lap_times=[round(float(t), 2) for t in times],
                total=round(float(sum(times)), 2), collisions=coll, t_end=round(sim.t, 1), vmax=round(vmax, 1),
                fast_ms_p95=round(1000 * float(np.percentile(t_fast, 95)), 2),
                plan_ms_mean=round(1000 * float(np.mean(t_plan)), 1),
                plan_ms_p95=round(1000 * float(np.percentile(t_plan, 95)), 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", required=True)
    ap.add_argument("--run", nargs="+", default=["practice", "race", "race-empty"])
    ap.add_argument("--data", default=None, help="data folder (default: <scratch>/<track>)")
    ap.add_argument("--max-time", type=float, default=300.0)
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--start", nargs=3, type=float, default=None, help="start pose x y yaw (base_link)")
    a = ap.parse_args()
    name = os.path.basename(os.path.normpath(a.track))
    out = os.environ.get("HARNESS_OUT", "")
    if not (a.data or out):
        ap.error("give --data <folder> or set HARNESS_OUT")
    data = a.data or os.path.join(out, name)
    for r in a.run:
        if r == "practice":
            shutil.rmtree(data, ignore_errors=True)
            os.makedirs(data)
            res = run(a.track, "practice", data, a.max_time, a.laps, verbose=not a.quiet)
        elif r == "race":
            res = run(a.track, "race", data, a.max_time, a.laps, verbose=not a.quiet, start=a.start)
        else:
            empty = data + "_empty"
            shutil.rmtree(empty, ignore_errors=True)
            os.makedirs(empty)
            res = run(a.track, "race", empty, a.max_time, a.laps, verbose=not a.quiet)
            res["mode"] = "race-empty"
        print("RESULT", name, res, flush=True)


if __name__ == "__main__":
    main()
