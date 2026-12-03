"""ROS-independent driving logic (tested offline with tools/sim_harness.py).

  MAP   : no track known. Drive the LiDAR path with MPPI, build the global map, and when the loop
          closes build centerline + raceline in a background thread.
  RACE  : MPPI on the raceline with the planned speed profile + live LiDAR obstacle costs.

practice : MAP on lap 1 (or load an earlier practice's track), then RACE while learning per-segment
           limits; track.npz, centerline.csv, raceline.csv, map.pgm/yaml, calib.json are written
           to F1TENTH_DATA_DIR.
race     : load the practice files (read-only) and RACE with the learned limits. No files or a map
           that does not match what the LiDAR sees -> MAP first, then RACE with default limits.
"""
import math
import os
import threading
import time

import numpy as np

from .calibration import Calibration
from .lidar import LocalGrid
from .mapping import GlobalMap, LoopDetector
from .mppi import MPPI, Reference
from .params import Params
from .reactive import ReactivePlanner
from .speed import lap_time, speed_profile
from .track import Track, build_track, load_json, save_json
from .vehicle import Model, state_from_odom

CALIB_FILE = "calib.json"


class Driver:
    def __init__(self, mode, data_dir, log=None, params=None, threaded=True):
        self.p = params or Params()
        p = self.p
        self.mode = mode if mode in ("practice", "race") else "race"
        self.data_dir = data_dir or ""
        self.log = log or (lambda s: None)
        self.threaded = threaded
        self.model = Model(p.veh)
        self.grid = LocalGrid(p)
        self.mppi = MPPI(p)
        self.react = ReactivePlanner(p)

        self.odom = None            # (x, y, yaw, vx, vy, r, t)
        self.scan = None
        self.scan_new = False
        self.d_est = 0.0            # estimated actual steering angle (servo model of our commands)
        self.cmd = (0.0, 0.0)
        self.t_cmd = None
        self.collision = False
        self.collisions = 0
        self._coll_edge = False

        self.state = "MAP"
        self.track = None
        self.ref = None
        self.calib = None
        self.gmap = None
        self.loop = None
        self.tick = 0
        self._build_thread = None
        self._built = None
        self._mismatch = 0
        self._checks = 0
        self.lap_s0 = None
        self.s_last = None
        self.lap_t0 = None
        self.lap_dist = 0.0
        self.laps_done = 0
        self.reverse_until = -1.0
        self.stuck_since = None
        self.info = {}

        if self.data_dir and os.path.isdir(self.data_dir):
            tr = None
            try:
                tr = Track.load(self.data_dir, p)
            except Exception as ex:          # corrupt files must never stop the car
                self.log(f"could not load track: {ex}")
            if tr is not None:
                data = load_json(os.path.join(self.data_dir, CALIB_FILE))
                self._use_track(tr, data)
                self.log(f"loaded track from {self.data_dir}")
        self.log(f"f1tenth_racing driver: mode={self.mode} state={self.state} data_dir={self.data_dir or '-'}")

    # ================================================================== inputs
    def on_odom(self, x, y, yaw, vx, vy, r, t):
        self.odom = (x, y, yaw, vx, vy, r, t)

    def on_scan(self, ranges, angles, rmax, t):
        self.scan = (np.asarray(ranges, float), angles, rmax, t)
        self.scan_new = True

    def on_collision(self, flag):
        if flag and not self.collision:
            self.collisions += 1
            self._coll_edge = True
            self.log(f"collision #{self.collisions}")
        self.collision = bool(flag)

    # ================================================================== track setup
    def _use_track(self, tr, calib_data=None):
        p = self.p
        self.track = tr
        self.calib = Calibration(tr.length, p, calib_data)
        self.ref = Reference(tr.field, tr.alpha, tr.psi_r, tr.vref, tr.race_xy)
        self._plan_speeds()
        self.state = "RACE"
        self.mppi.reset()
        self.lap_s0 = None
        self._mismatch = 0
        self._checks = 0

    def _seg_alat(self, a_seg):
        seg = self.calib.seg_of(self.track.field.s)
        return a_seg[seg]

    def _plan_speeds(self):
        p, tr = self.p, self.track
        if self.mode == "practice":
            a_seg, v_seg = self.calib.practice_limits()
        elif np.any(self.calib.proven > 0):
            a_seg, v_seg = self.calib.race_limits()
        else:
            a_seg = np.full(self.calib.nseg, p.a_lat_default)
            v_seg = np.full(self.calib.nseg, p.v_top_default)
        a = self._seg_alat(a_seg)
        vt = self._seg_alat(np.broadcast_to(v_seg, (self.calib.nseg,)))
        v = speed_profile(tr.kappa, tr.race_ds, a, vt, p.veh, p, p.brake_growth)
        tr.vref[:] = v
        self.calib.set_used(a_seg, v_seg)
        self.log(f"speed plan: a_lat {np.median(a):.1f} (min {a.min():.1f}) v_top {np.max(vt):.1f} "
                 f"(min {np.min(vt):.1f}): v {v.min():.1f}..{v.max():.1f} m/s, "
                 f"planned lap {lap_time(v, tr.race_ds):.1f} s")

    # ================================================================== main step
    def step(self, now):
        """Returns (steering_angle, speed) to publish."""
        p = self.p
        if self.odom is None or self.scan is None:
            return self._send(0.0, 1.0 if self.odom is not None else 0.5, now)
        x, y, yaw, vx, vy, r, _ = self.odom
        pose = (x, y, yaw)
        if self.scan_new:
            ranges, angles, rmax, _ = self.scan
            self.grid.update(ranges, angles, rmax, pose)
            self.scan_new = False
        self.tick += 1

        # steering estimate: our own commands through the simulator's servo
        if self.t_cmd is not None:
            self.d_est = float(self.model.steer_step(self.d_est, self.cmd[0], min(now - self.t_cmd, 0.1)))

        # background build finished?
        if self._built is not None:
            tr, self._built = self._built, None
            self._use_track(tr)
            if self.mode == "practice":
                self._save_track()

        if self.state == "RACE" and self.track is not None and self.tick % 4 == 0:
            self._check_map()

        if self.state == "MAP":
            self._mapping(pose, now)

        # recovery: reversing out of a stuck position
        if now < self.reverse_until:
            return self._send(0.0, p.reverse_speed, now)
        v = math.hypot(vx, vy)
        if self.cmd[1] > 0.5 and v < 0.3 and self.tick > 40:
            if self.stuck_since is None:
                self.stuck_since = now
            elif now - self.stuck_since > p.stuck_time:
                self.stuck_since = None
                self.reverse_until = now + p.reverse_time
                self.mppi.reset()
                self.log("stuck: reversing")
                return self._send(0.0, p.reverse_speed, now)
        else:
            self.stuck_since = None

        x0 = state_from_odom(p.veh, x, y, yaw, vx, vy, r, self.d_est)
        x0 = tuple(float(q[0]) for q in self.model.step(tuple(np.array([q]) for q in x0),
                                                          self.cmd[0], self.cmd[1], p.latency))

        if self.state == "RACE":
            ref, fns, v_cap = self.ref, [self.track.static.sample, self.grid.dist.sample], None
            self._race_bookkeeping(x0, now)
        else:
            ref = self.react.reference(self.grid, p.react_v_max)
            fns, v_cap = [self.grid.dist.sample], p.react_v_max
            if ref is None:
                return self._fallback(now)
        steer, speed = self.mppi.solve(x0, ref, fns, now, v_cap)
        speed = max(speed, float(self.mppi.min_speed_cmd(x0[3])))
        self.info.update(state=self.state, ms=self.mppi.last_ms, K=self.mppi.K, alive=self.mppi.alive_frac)
        return self._send(steer, speed, now)

    def _send(self, steer, speed, now):
        self.cmd = (float(steer), float(speed))
        self.t_cmd = now
        return self.cmd

    def _fallback(self, now):
        """No usable path (should be rare): steer to the most open direction, slowly."""
        ranges, angles, rmax, _ = self.scan
        rr = np.nan_to_num(ranges, nan=0.0, posinf=rmax)
        front = np.abs(angles) < math.radians(80)
        a = float(angles[front][int(np.argmax(rr[front]))]) if front.any() else 0.0
        return self._send(float(np.clip(a, -0.4, 0.4)), 1.0, now)

    # ================================================================== mapping
    def _mapping(self, pose, now):
        p = self.p
        if self.gmap is None:
            self.gmap = GlobalMap(p, pose[:2])
            self.loop = LoopDetector(p, pose)
            self.log("mapping: first lap from the LiDAR")
        if self.tick % p.map_every == 0 and self.grid.ranges is not None and self._build_thread is None:
            self.gmap.integrate(pose, self.grid.ranges, self.grid.angles, self.grid.rmax)
        if self._build_thread is None and self.loop.update(pose[0], pose[1]):
            self.log(f"loop closed after {self.loop.dist:.0f} m: building centerline + raceline")
            loop_xy = self.loop.loop()
            if self.threaded:
                self._build_thread = threading.Thread(target=self._build, args=(loop_xy,), daemon=True)
                self._build_thread.start()
            else:
                self._build(loop_xy)

    def _build(self, loop_xy):
        t0 = time.perf_counter()
        try:
            tr = build_track(self.gmap, loop_xy, self.p, self.log)
        except Exception as ex:
            self.log(f"track build failed: {ex!r}")
            tr = None
        if tr is None:                       # keep mapping, try again next lap
            self.loop = LoopDetector(self.p, (loop_xy[-1, 0], loop_xy[-1, 1], self.odom[2]))
            self._build_thread = None
            return
        self.log(f"track built in {time.perf_counter() - t0:.2f} s")
        self._built = tr
        self._build_thread = None
        self.gmap = None                     # free the big arrays

    def _save_track(self):
        if not self.data_dir:
            return
        try:
            self.track.save(self.data_dir, {"length": self.track.length, "made": time.time()})
            save_json(os.path.join(self.data_dir, CALIB_FILE), self.calib.to_json())
            self.log(f"saved track files to {self.data_dir}")
        except OSError as ex:
            self.log(f"could not save track: {ex}")

    def _check_map(self):
        """Do the LiDAR returns lie on the walls of the loaded map? If not, map again."""
        hw = self.grid.hits_world()
        if len(hw) < 50:
            return
        d = self.track.static.sample(hw[::4, 0], hw[::4, 1])
        frac = float(np.mean(d < 0.3))
        self._checks += 1
        self._mismatch = self._mismatch + 1 if frac < 0.5 else 0
        if self._mismatch >= 10:
            self.log(f"the map does not match the LiDAR ({frac:.0%} of returns on known walls): mapping again")
            self.track = None
            self.ref = None
            self.state = "MAP"
            self.gmap = None
            self.mppi.reset()

    # ================================================================== laps + calibration
    def _race_bookkeeping(self, x0, now):
        p, tr = self.p, self.track
        idx, s, e, ok = tr.field.lookup(np.array([x0[0]]), np.array([x0[1]]))
        if not ok[0]:
            return
        s = float(s[0]) % tr.length
        i = int(idx[0])
        if self.lap_s0 is None:
            self.lap_s0, self.s_last, self.lap_t0, self.lap_dist = s, s, now, 0.0
            self.calib.new_lap()
            return
        ds = (s - self.s_last + 0.5 * tr.length) % tr.length - 0.5 * tr.length
        self.lap_dist += ds
        self.s_last = s
        # body clearance (map + LiDAR) and tracking error, per segment
        c, sn = math.cos(x0[2]), math.sin(x0[2])
        base = p.veh.body_dx - p.veh.lr
        clr = 9.0
        for off in p.circle_dx:
            px, py = np.array([x0[0] + (base + off) * c]), np.array([x0[1] + (base + off) * sn])
            clr = min(clr, float(tr.static.sample(px, py)[0]), float(self.grid.dist.sample(px, py)[0]))
        err = abs(float(e[0]) - float(tr.alpha[i]))
        self.calib.observe(s, err, clr - p.car_radius, self._coll_edge or self.collision, x0[4])
        self._coll_edge = False
        self.info.update(s=s, err=err, clr=clr - p.car_radius, vref=float(tr.vref[i]))
        if self.lap_dist >= tr.length - 1.0:
            lap_t = now - self.lap_t0
            full = True
            self.laps_done += 1
            self.log(f"lap {self.laps_done} (own timing) {lap_t:.2f} s")
            if self.mode == "practice":
                self.log(self.calib.end_lap(lap_t, full))
                self._plan_speeds()
                if self.data_dir:
                    try:
                        save_json(os.path.join(self.data_dir, CALIB_FILE), self.calib.to_json())
                    except OSError as ex:
                        self.log(f"could not save calibration: {ex}")
            else:
                self.calib.new_lap()
            self.lap_dist = 0.0
            self.lap_t0 = now
