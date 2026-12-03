"""ROS-independent driving logic (tested offline with tools/sim_harness.py).

Two loops:
  step()  100 Hz  tracking: LQR steering + jerk-limited speed on the current reference
                   (raceline, or the LiDAR path while mapping) + the latest MPPI offsets
  plan()   20 Hz  LiDAR grid, mapping / map check, reactive path, MPPI over the references

States:
  MAP   : no track known. Follow the LiDAR path, build the global map, and when the loop closes
          build centerline + raceline in a background thread.
  RACE  : follow the raceline with the planned speed profile; MPPI (closed-loop rollouts of the
          nonlinear model) shifts the line / slows down when the LiDAR or the map says so.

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
from .tracker import Tracker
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
        self.tracker = Tracker(p, 1.0 / p.fast_hz, p.roll_dt)
        self.mppi = MPPI(p, self.tracker)
        self.react = ReactivePlanner(p)
        self.react_ref = None       # latest LiDAR path (MAP, or RACE when off the line)
        self.plan_obj = None        # latest MPPI offsets
        self._pending = None        # (plan, time it becomes available)
        self.a_cmd = 0.0
        self.de_f = 0.0             # rate-limited MPPI offsets used by the tracker
        self.dv_f = 0.0
        self.off_line = False
        self._lap_done = None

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
                try:
                    self._use_track(tr, data)
                except Exception as ex:          # unusable calibration: keep the track, default limits
                    self.log(f"could not use calibration: {ex!r}")
                    self._use_track(tr, None)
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
        self.ref = Reference(tr.field, tr.alpha, tr.psi_r, tr.kappa, tr.vref)
        self._plan_speeds()
        self.state = "RACE"
        self.mppi.reset()
        self.plan_obj = None
        self.lap_s0 = None
        self._mismatch = 0
        self._checks = 0

    def _per_point(self, seg_vals):
        seg = self.calib.seg_of(self.track.field.s)
        return np.broadcast_to(np.asarray(seg_vals, float), (self.calib.nseg,))[seg]

    def _plan_speeds(self):
        p, tr = self.p, self.track
        if self.mode == "practice":
            s_seg, v_seg = self.calib.practice_limits()
        elif self.calib.has_data():
            s_seg, v_seg = self.calib.race_limits()
        else:
            s_seg = np.full(self.calib.nseg, p.slip_default)
            v_seg = np.full(self.calib.nseg, p.v_top_default)
        sl, vt = self._per_point(s_seg), self._per_point(v_seg)
        v = speed_profile(tr.kappa, tr.race_ds, sl, vt, p.veh, p)
        tr.vref[:] = v
        self.calib.set_used(s_seg, v_seg)
        self.log(f"speed plan: slip {np.median(sl):.2f} (min {sl.min():.2f}) v_top {np.max(vt):.1f} "
                 f"(min {np.min(vt):.1f}): v {v.min():.1f}..{v.max():.1f} m/s, "
                 f"planned lap {lap_time(v, tr.race_ds):.1f} s")

    # ================================================================== 100 Hz tracking
    def step(self, now):
        """Returns (steering_angle, speed) to publish."""
        p = self.p
        if self.odom is None:
            return self._send(0.0, 0.0, now)
        x, y, yaw, vx, vy, r, _ = self.odom
        self.tick += 1
        dt = 1.0 / p.fast_hz if self.t_cmd is None else min(max(now - self.t_cmd, 1e-3), 0.1)
        if self.t_cmd is not None:
            self.d_est = float(self.model.steer_step(self.d_est, self.cmd[0], dt))

        if self._pending is not None and now >= self._pending[1]:
            self.plan_obj, self._pending = self._pending[0], None

        # recovery: reversing out of a stuck position
        if now < self.reverse_until:
            self.a_cmd = 0.0
            return self._send(0.0, p.reverse_speed, now)
        v = math.hypot(vx, vy)
        if self.cmd[1] > 0.5 and v < 0.3 and self.tick > 300:
            if self.stuck_since is None:
                self.stuck_since = now
            elif now - self.stuck_since > p.stuck_time:
                self.stuck_since = None
                self.reverse_until = now + p.reverse_time
                self.mppi.reset()
                self.plan_obj = None
                self.log("stuck: reversing")
                return self._send(0.0, p.reverse_speed, now)
        else:
            self.stuck_since = None

        x0 = state_from_odom(p.veh, x, y, yaw, vx, vy, r, self.d_est)
        racing = self.state == "RACE" and self.ref is not None
        ref = self.ref if racing else self.react_ref
        if racing and self.tick % 2 == 0:
            self._race_bookkeeping(x0, now)
        de = dv = 0.0
        if self.plan_obj is not None and now - self.plan_obj.t0 < 0.5:
            de, dv = self.plan_obj.at(now)
        # MPPI updates at 20 Hz: move the offsets the tracker sees smoothly, never in steps
        self.de_f += float(np.clip(de - self.de_f, -p.de_rate * dt, p.de_rate * dt))
        self.dv_f += float(np.clip(dv - self.dv_f, -p.dv_rate * dt, p.dv_rate * dt))
        de, dv = self.de_f, self.dv_f
        err = None
        if ref is not None:
            err = self._errors(ref, x0, de, dv)
            if not err["ok"][0] and racing:
                self.off_line = True
                err = self._errors(self.react_ref, x0, 0.0, 0.0) if self.react_ref is not None else None
            else:
                self.off_line = False
        if err is None or not err["ok"][0]:
            return self._fallback(now)
        steer, speed = self._track(err, x0, dt)
        self.info.update(state=self.state, de=de, dv=dv)
        return self._send(steer, speed, now)

    def _errors(self, ref, x0, de, dv):
        a = np.array
        return self.tracker.errors(ref, a([x0[0]]), a([x0[1]]), a([x0[2]]), a([x0[4]]), a([x0[3]]), de, dv)

    def _track(self, err, x0, dt):
        tr = self.tracker
        v = np.array([x0[3]])
        a = tr.accel(err, v, np.array([self.a_cmd]), dt)
        self.a_cmd = float(a[0])
        speed = float(tr.speed_cmd(v, a, err["vref"] + 0.3)[0])
        steer = float(tr.steer(tr.lqr_fast, err, v, a, np.array([x0[4]]), np.array([x0[5]]),
                               np.array([x0[6]]), np.array([self.cmd[0]]))[0])
        self.info.update(vref=float(err["vref"][0]), err=abs(float(err["e"][0])))
        return steer, speed

    def _send(self, steer, speed, now):
        self.cmd = (float(steer), float(speed))
        self.t_cmd = now
        return self.cmd

    def _fallback(self, now):
        """No usable path (should be rare): steer to the most open direction, slowly."""
        self.a_cmd = 0.0
        if self.scan is None:
            return self._send(0.0, 0.5, now)
        ranges, angles, rmax, _ = self.scan
        rr = np.nan_to_num(ranges, nan=0.0, posinf=rmax)
        front = np.abs(angles) < math.radians(80)
        a = float(angles[front][int(np.argmax(rr[front]))]) if front.any() else 0.0
        return self._send(float(np.clip(a, -0.4, 0.4)), 1.0, now)

    # ================================================================== 20 Hz planning
    def plan(self, now, ready_delay=0.0):
        """LiDAR grid, mapping, reactive path and MPPI. ready_delay: when the result may be used
        (the offline harness emulates the computation time; on the car it is 0)."""
        p = self.p
        if self.odom is None or self.scan is None:
            return
        x, y, yaw, vx, vy, r, _ = self.odom
        pose = (x, y, yaw)
        if self.scan_new:
            ranges, angles, rmax, _ = self.scan
            self.grid.update(ranges, angles, rmax, pose)
            self.scan_new = False
        self.ptick = getattr(self, "ptick", 0) + 1
        if self._built is not None:              # background build finished
            tr, self._built = self._built, None
            self._use_track(tr)
            if self.mode == "practice":
                self._save_track()
        if self._lap_done is not None:           # practice lap finished: learn, re-plan speeds
            lap_t, self._lap_done = self._lap_done, None
            self.log(self.calib.end_lap(lap_t, True))
            self._plan_speeds()
            if self.data_dir:
                try:
                    save_json(os.path.join(self.data_dir, CALIB_FILE), self.calib.to_json())
                except OSError as ex:
                    self.log(f"could not save calibration: {ex}")
        if self.state == "RACE" and self.track is not None:
            self._check_map()
        if self.state == "MAP":
            self._mapping(pose, now)
        if self.state == "MAP" or self.off_line:
            self.react_ref = self.react.reference(self.grid, p.react_v_max, visited=self._visited_body(pose))
        x0 = state_from_odom(p.veh, x, y, yaw, vx, vy, r, self.d_est)
        if self.state == "RACE":
            ref, fns, vcap = self.ref, [self.track.static.sample, self.grid.dist.sample], None
        else:
            ref, fns, vcap = self.react_ref, [self.grid.dist.sample], p.react_v_max
        if not p.use_mppi or ref is None or self.off_line:
            self._pending = None
            self.plan_obj = None
            return
        try:
            plan = self.mppi.solve(x0, self.a_cmd, ref, fns, now, vcap, self.cmd[0])
        except Exception as ex:                  # never let the planner stop the car
            self.log(f"mppi error: {ex!r}")
            return
        self._pending = (plan, now + ready_delay)
        self.info.update(ms=self.mppi.last_ms, K=self.mppi.K, alive=self.mppi.alive_frac)

    # ================================================================== mapping
    def _mapping(self, pose, now):
        p = self.p
        if self.gmap is None:
            self.gmap = GlobalMap(p, pose[:2])
            self.loop = LoopDetector(p, pose)
            self.log("mapping: first lap from the LiDAR")
        if self.ptick % p.map_every == 0 and self.grid.ranges is not None and self._build_thread is None:
            self.gmap.integrate(pose, self.grid.ranges, self.grid.angles, self.grid.rmax)
        if self._build_thread is None and self.loop.update(pose[0], pose[1]):
            self.log(f"loop closed after {self.loop.dist:.0f} m: building centerline + raceline")
            loop_xy = self.loop.loop()
            if self.threaded:
                self._build_thread = threading.Thread(target=self._build, args=(loop_xy,), daemon=True)
                self._build_thread.start()
            else:
                self._build(loop_xy)

    def _visited_body(self, pose):
        """Driven trail from 40 m to 4 m behind the car, in the base_link frame."""
        if self.loop is None or len(self.loop.path) < 20:
            return None
        P = np.asarray(self.loop.path[-400:], float)
        seg = np.hypot(*np.diff(P, axis=0).T)
        back = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])     # distance back from the car
        P = P[(back > 4.0) & (back < 40.0)]
        if len(P) == 0:
            return None
        x, y, yaw = pose
        c, sn = math.cos(yaw), math.sin(yaw)
        dx, dy = P[:, 0] - x, P[:, 1] - y
        return np.column_stack([c * dx + sn * dy, -sn * dx + c * dy])[::3]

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
        if self._mismatch >= 20:
            self.log(f"the map does not match the LiDAR ({frac:.0%} of returns on known walls): mapping again")
            self.track = None
            self.ref = None
            self.state = "MAP"
            self.gmap = None
            self.mppi.reset()

    # ================================================================== laps + calibration
    def _race_bookkeeping(self, x0, now):
        p, tr = self.p, self.track
        if tr is None:
            return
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
            self.laps_done += 1
            self.log(f"lap {self.laps_done} (own timing) {lap_t:.2f} s")
            if self.mode == "practice":
                self._lap_done = lap_t            # evaluated by the planning loop
            else:
                self.calib.new_lap()
            self.lap_dist = 0.0
            self.lap_t0 = now
