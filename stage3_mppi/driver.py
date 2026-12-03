"""ROS-independent driving logic (so it can be tested offline).
State machine: practice = learn (lap 0 reactive, laps 1-3 follow + calibrate) ; race = use files."""
import json
import math
import os
import threading

import numpy as np

from . import trackmodel as tm
from .grid import LocalGrid, side_clearance, wall_gaps
from .mppi import MPPI
from .params import Params
from .reactive import gap_fallback, ridge_path
from .speedplan import SpeedPlanner, line_free_distance
from .stanley import arc_free_distance, stanley_command

SAFE_FILE = "line_safe.csv"
OPT_FILE = "line_opt.csv"
CALIB_FILE = "calib.json"
ZONES_FILE = "crash_spots.json"


class StageDriver:
    def __init__(self, mode, data_dir, log=None, params=None, threaded=True):
        self.p = params or Params()
        self.mode = mode if mode in ("practice", "race") else "race"
        self.data_dir = data_dir or ""
        self.log = log or (lambda s: None)
        self.threaded = threaded
        self.grid = LocalGrid(self.p)
        self.mppi = MPPI(self.p)

        self.pose = None            # (x, y, yaw) from odometry
        self.v = 0.0
        self.racing = False
        self.laps = 0
        self.collisions = 0
        self.lap_collisions = 0
        self.in_collision = False
        self.slow = 1.0
        self.d_cmd = 0.0
        self.t_prev = None
        self.stuck_since = None
        self.rev_until = -1.0
        self.rev_steer = 0.0
        self.rev_count = 0
        self.rev_straight_until = -1.0
        self._last_scale_cut = -1e9
        self.lap_incidents = 0
        self.incidents = 0
        self.spots = []             # crash spots (x, y) of this session / loaded from practice
        self.coll_t0 = -1e9
        self.yaw_rate = 0.0
        self._yaw_prev = None
        self.rev_spot = None        # (x, y, t) where the last reverse started
        self.coll_pending = False   # a new collision that has not been handled yet
        self.rejoin = False         # driving the LiDAR centre path back to the line
        self.rejoin_t0 = 0.0
        self.rejoin_ok_since = None
        self.t_start = None
        self.n_rev = 0
        self.plan = None            # SpeedPlanner for the current line + scale
        self._scan = None           # last (ranges, angles, range_max), for the line LiDAR check
        self._dbg = ""

        self.rec = []
        self.last_rec = None
        self.safe_ref = None
        self.opt_ref = None
        self.line_ref = None
        self.kind = "safe"
        self.scale = self.p.first_scale
        self.race_scale = self.p.default_race_scale
        self.lap_log = []
        self.lap_t0 = None
        self._last_info = -1e9

        if self.mode == "race":
            self._load_race()
            if self.line_ref is not None and self.p.speed_planner:
                self._get_plan(self.race_scale)
                self.log(self.plan.summary() + f", {len(self.spots)} practice crash spot(s) slowed")
        self.log(f"stage3_mppi v5 driver mode={self.mode} data_dir={self.data_dir or '-'} "
                 f"line={'yes' if self.line_ref is not None else 'no (reactive)'} race_scale={self.race_scale:.2f}")

    # ------------------------------------------------------------ files
    def _path(self, name):
        return os.path.join(self.data_dir, name) if self.data_dir else ""

    def _load_race(self):
        try:
            with open(self._path(ZONES_FILE)) as f:
                self.spots = [(float(a), float(b)) for a, b in json.load(f).get("spots", [])][:50]
        except Exception:
            self.spots = []
        calib = {}
        try:
            with open(self._path(CALIB_FILE)) as f:
                calib = json.load(f)
        except Exception:
            pass
        order = [calib.get("line", "safe"), "safe" if calib.get("line") == "opt" else "opt"]
        for kind in order:
            line = tm.load_line(self._path(OPT_FILE if kind == "opt" else SAFE_FILE))
            if line is not None:
                self.line_ref = tm.LineRef(line, self.p)
                if kind != calib.get("line"):
                    calib["speed_scale_ok"] = self.p.default_race_scale
                break
        try:
            s = float(calib.get("speed_scale_ok", self.p.default_race_scale / 1.05))
        except (TypeError, ValueError):
            s = self.p.default_race_scale / 1.05
        self.race_scale = float(np.clip(s * 1.05, 0.5, 1.2))

    def _save(self, name, arr):
        if self.data_dir and self.mode == "practice":
            try:
                tm.save_atomic(self._path(name), arr)
            except OSError as e:
                self.log(f"save failed {name}: {e}")

    def _write_calib(self):
        if not (self.data_dir and self.mode == "practice"):
            return
        good = [(t, k, sc) for k, sc, c, t in self.lap_log if c and t]
        if good:
            _, kind, s = min(good)          # the fastest collision-free practice lap decides
        else:
            kind, s = "safe", 0.6
        try:
            tm.save_json_atomic(self._path(CALIB_FILE), {"line": kind, "speed_scale_ok": s,
                                                         "laps": [[k, round(sc, 3), c, round(t or 0, 1)] for k, sc, c, t in self.lap_log]})
        except OSError as e:
            self.log(f"save failed calib: {e}")
        self.log(f"calib line={kind} scale_ok={s:.2f}")

    # ------------------------------------------------------------ events
    def on_odom(self, x, y, yaw, v):
        self.pose = (x, y, yaw)
        self.v = v

    def on_status(self, racing):
        self.racing = bool(racing)

    def on_collision(self, flag):
        if flag and not self.in_collision:
            self.collisions += 1
            self.lap_collisions += 1
            self.slow = 0.7
            self.coll_pending = True
            self.coll_t0 = self.t_prev if self.t_prev is not None else 0.0
            now = self.t_prev if self.t_prev is not None else 0.0
            note = ""
            if now - self._last_scale_cut > 2.0:          # one incident per 2 s
                self._last_scale_cut = now
                self.lap_incidents += 1
                self.incidents += 1
                note = self._crash_spot()
                if self.mode == "race" and self.incidents >= self.p.global_cut_after:
                    # crashing in several places: the grip estimate is too high everywhere
                    self.race_scale = max(0.5, self.race_scale * self.p.global_cut)
                    note += f", race_scale={self.race_scale:.2f}"
            self.log(f"collision #{self.collisions} (lap {self.laps}){note}")
        self.in_collision = bool(flag)

    def on_lap_count(self, n):
        if n == self.laps:
            return
        prev, self.laps = self.laps, n
        now = self.t_prev if self.t_prev is not None else 0.0
        self._lap_time = None if self.lap_t0 is None else now - self.lap_t0
        self.lap_t0 = now
        if self.mode == "practice":
            if prev >= 1:
                self._finish_practice_lap()
            if n == 1:
                self._begin_line_laps()
        self.lap_collisions = 0
        self.lap_incidents = 0
        self.log(f"lap_count={n} kind={self.kind} scale={self.scale:.2f}")

    def _begin_line_laps(self):
        rec = np.array(self.rec)
        quick = tm.build_line(rec, self.p, optimize=False)
        if quick is None:
            self.log("lap recording too short: staying reactive")
            return
        self._save(SAFE_FILE, quick)
        self.safe_ref = tm.LineRef(quick, self.p)
        self.line_ref, self.kind, self.scale = self.safe_ref, "safe", self.p.first_scale
        self._write_calib()
        if self.threaded:
            threading.Thread(target=self._optimize, args=(rec,), daemon=True).start()
        else:
            self._optimize(rec)

    def _optimize(self, rec):
        try:
            full = tm.build_line(rec, self.p, optimize=True)
            if full is not None:
                self._save(OPT_FILE, full)
                self.opt_ref = tm.LineRef(full, self.p)
                self.log(f"optimised line ready ({len(full)} pts, vmax {full[:, 2].max():.1f})")
        except Exception as e:  # never let the helper thread matter
            self.log(f"optimise failed: {e!r}")

    def _finish_practice_lap(self):
        if self.line_ref is None:
            return
        # one incident is accepted: its spot is slowed down from now on (and in the race), so it
        # should not drag the corner speed of the whole lap down
        clean = self.lap_incidents <= self.p.calib_incidents_ok
        self.lap_log.append((self.kind, self.scale, clean, self._lap_time))
        self._write_calib()
        up, down = self.p.scale_up, self.p.scale_down
        if clean:
            self.scale = float(np.clip(self.scale * up, 0.5, 1.3))
            if self.opt_ref is not None:
                self.kind, self.line_ref = "opt", self.opt_ref
        else:
            self.scale = float(np.clip(self.scale * down, 0.5, 1.3))
            if self.kind == "opt":
                self.kind, self.line_ref = "safe", self.safe_ref
            elif self.opt_ref is not None:
                self.kind, self.line_ref = "opt", self.opt_ref

    # ------------------------------------------------------------ main loop
    def on_scan(self, ranges, angles, range_max, now):
        r = np.asarray(ranges, dtype=float)
        if self.t_prev is not None:
            self.slow = min(1.0, self.slow + 0.05 * min(max(now - self.t_prev, 0.0), 0.5))
        self.t_prev = now
        if self.t_start is None:
            self.t_start = now
        self._update_yaw_rate(now)
        self.grid.update(r, angles, range_max)
        self._scan = (r, np.asarray(angles, dtype=float), float(range_max))
        self._record(r, angles, range_max)
        try:
            steer, speed = self._plan(now)
        except Exception as e:
            self.log(f"planner error {e!r}: fallback")
            steer, speed = gap_fallback(r, angles, range_max)
            self.mppi.reset()
        steer, speed = self._recovery(steer, speed, r, angles, now)
        steer = float(np.clip(steer, -self.p.steer_max, self.p.steer_max))
        speed = float(np.clip(speed, -1.5, self.p.v_max))
        self.d_cmd = steer
        if now - self._last_info > 2.0:
            self._last_info = now
            self.log(f"t={now:.1f} mode={self.mode} laps={self.laps} v={self.v:.2f} cmd={speed:.2f} "
                     f"K={self.mppi.K} solve={self.mppi.last_ms:.1f}ms kind={self.kind} "
                     f"scale={self.scale if self.mode == 'practice' else self.race_scale:.2f} "
                     f"coll={self.collisions} ref={self._ref_name}{self._dbg}")
        return steer, speed

    _ref_name = "-"

    def _update_yaw_rate(self, now):
        """Yaw rate from successive odometry poses (smoothed); used to damp the steering at speed."""
        if self.pose is None:
            return
        if self._yaw_prev is not None and now - self._yaw_prev[1] > 1e-3:
            dy = (self.pose[2] - self._yaw_prev[0] + math.pi) % (2.0 * math.pi) - math.pi
            r = dy / (now - self._yaw_prev[1])
            self.yaw_rate += 0.5 * (r - self.yaw_rate)
        self._yaw_prev = (self.pose[2], now)

    def _record(self, r, ang, rmax):
        if not (self.mode == "practice" and self.racing and self.laps == 0 and self.pose is not None):
            return
        x, y, yaw = self.pose
        if self.last_rec is not None and math.hypot(x - self.last_rec[0], y - self.last_rec[1]) < 0.2:
            return
        dl, dr = side_clearance(r, ang, rmax)
        self.rec.append((x, y, yaw, dl, dr))
        self.last_rec = (x, y)

    def _plan(self, now):
        p = self.p
        ref = None
        if self.line_ref is not None and self.pose is not None:
            base = self.scale if self.mode == "practice" else self.race_scale
            out = self._rejoin(now)
            if out is not None:
                return out
            if p.speed_planner:
                out = self._plan_line(base, now)
                if out is not None:
                    return out
            sc = base * self.slow
            if not p.speed_planner and p.tracker in ("stanley", "hybrid"):
                cmd = stanley_command(self.line_ref, self.pose, self.v, sc, p)
                if cmd is not None:
                    free = arc_free_distance(self.grid, cmd[0], p)
                    need = max(self.v, 0.0) ** 2 / 8.0 + p.blocked_margin
                    if p.tracker == "stanley" or free >= need:
                        self._ref_name = "stanley"
                        speed = min(cmd[1], math.sqrt(2.0 * 4.0 * max(free - 0.3, 0.0)) + 0.8)
                        return cmd[0], speed
            if not p.speed_planner:
                ref = self.line_ref.reference(*self.pose, sc)
        self._ref_name = "line" if ref is not None else "ridge"
        if ref is None:
            cap = p.v_react_practice if self.mode == "practice" else p.v_react_race
            ref = ridge_path(self.grid, p, cap * max(self.slow, 0.6))
        return self.mppi.solve(self.grid, ref, max(self.v, 0.0), self.d_cmd, now)

    # ------------------------------------------------------------ race speed planner
    def _get_plan(self, scale):
        pl = self.plan
        if pl is None or pl.xy is not self.line_ref.xy or abs(pl.scale - scale) > 1e-6:
            self.plan = SpeedPlanner(self.line_ref.xy, self.p, scale)
            for sx, sy in self.spots:                      # remembered crash spots
                i = int(np.argmin((self.plan.xy[:, 0] - sx) ** 2 + (self.plan.xy[:, 1] - sy) ** 2))
                self.plan.slow_zone(i)
        return self.plan

    def _crash_spot(self):
        """Remember where the car crashed and slow the speed plan down around it."""
        if self.pose is None:
            return ""
        self.spots.append((float(self.pose[0]), float(self.pose[1])))
        if self.mode == "practice" and self.data_dir:
            try:
                tm.save_json_atomic(self._path(ZONES_FILE), {"spots": self.spots})
            except OSError as e:
                self.log(f"save failed spots: {e}")
        if self.plan is not None and self.line_ref is not None and self.plan.xy is self.line_ref.xy:
            i, dist = self.line_ref.locate(*self.pose[:2])
            if dist < 3.0:
                z = self.plan.slow_zone(i)
                return f" -> slower around here (grip x{z:.2f})"
        return ""

    def _plan_line(self, scale, now):
        """Follow the saved line at the memorised speed profile. Returns (steer, speed), or None
        when the car is off the line (caller falls back to the reactive ridge path)."""
        p, line = self.p, self.line_ref
        plan = self._get_plan(scale)
        x, y, yaw = self.pose
        v = max(self.v, 0.0)
        i, dist = line.locate(x, y)
        if dist > p.line_lost_dist:
            return None
        # 1. memorised profile, looked up a little ahead of the nearest waypoint (latency)
        v_prof = plan.speed(i, v) * self.slow
        off = (dist - p.plan_cte_slow) / max(p.line_lost_dist - p.plan_cte_slow, 1e-3)
        v_prof *= float(np.clip(1.0 - 0.4 * off, 0.6, 1.0))
        # 2. LiDAR safety along the line ahead: stop before anything sitting on the line
        free = p.plan_check_dist
        if self._scan is not None:
            free = line_free_distance(line.xy, i, self.pose, *self._scan, p, p.plan_check_dist)
        v_safe = math.sqrt(2.0 * p.plan_brake * max(free - p.plan_stop_margin, 0.0)) + 0.5
        target = min(v_prof, v_safe)
        # unsettled car (big heading error to the line): brake towards rejoin speed
        _, he = self._line_error()
        if abs(he) > p.unsettled_he:
            target = min(target, max(p.rejoin_v, v - 6.0 * (abs(he) - p.unsettled_he) / 0.3))
        self._dbg = f" vprof={v_prof:.1f} free={free:.1f}"
        # 3. steering: Stanley on the line. MPPI only takes over when the LiDAR shows the line itself
        #    blocked AND the car is already slow: an MPPI hand-over at 8-10 m/s was the main crash cause.
        if p.tracker in ("stanley", "hybrid"):
            # steer for where the car will be after the control delay, and damp the yaw motion:
            # without this the car swung +-0.8 rad at 10-12 m/s in the simulator and hit the wall
            T, r = p.steer_latency, self.yaw_rate
            pred = (x + v * T * math.cos(yaw + 0.5 * r * T), y + v * T * math.sin(yaw + 0.5 * r * T), yaw + r * T)
            cmd = stanley_command(line, pred, v, 1.0, p)
            if cmd is not None:
                kap = float(plan.kappa[line.locate(*pred[:2])[0]])
                damp = p.yaw_damp * min(v / 4.0, 1.0) * (r - v * kap)
                cmd = (float(np.clip(cmd[0] - damp, -p.steer_max, p.steer_max)), cmd[1])
                need = v * v / (2.0 * p.plan_brake) + p.blocked_margin
                blocked = free < need
                if p.tracker == "stanley" or not blocked or v > p.mppi_max_v:
                    self._ref_name = "plan" if not blocked else "plan-brake"
                    if dist > p.plan_arc_check_dist:
                        # off the line: the line check says little about where the car is heading
                        near = arc_free_distance(self.grid, cmd[0], p, max_dist=p.plan_near_dist + 0.15)
                        if near < p.plan_near_dist:
                            target = min(target, math.sqrt(2.0 * 4.0 * max(near - 0.3, 0.0)) + 0.8)
                    return self._wall_guard(cmd[0], target, v)
        ref = line.reference(x, y, yaw, self.slow, v=plan.v)
        if ref is None:
            return None
        ref[:, 2] = np.minimum(ref[:, 2], max(v_safe, 2.5))
        self._ref_name = "plan-mppi"
        return self.mppi.solve(self.grid, ref, v, self.d_cmd, now)

    # ------------------------------------------------------------ wall guard / rejoin
    def _wall_guard(self, steer, speed, v):
        """LiDAR centering near walls: push the steering away from a side wall that is closer than
        wall_safe, and slow down in proportion. Does nothing while both walls are far enough."""
        p = self.p
        if self._scan is None:
            return steer, speed
        dl, dr = wall_gaps(*self._scan, p.wall_look + 0.35 * v)
        il, ir = max(p.wall_safe - dl, 0.0), max(p.wall_safe - dr, 0.0)
        if il == 0.0 and ir == 0.0:
            return steer, speed
        if il > 0.0 and ir > 0.0:                 # narrow: steer to the middle
            push = 0.5 * (dl - dr)
        else:
            push = ir - il                        # + = left (away from a right wall)
        steer = steer + p.wall_k * push
        speed = speed * max(1.0 - p.wall_slow * max(il, ir), 0.5)
        self._dbg += f" wall={min(dl, dr):.2f}"
        return steer, speed

    def _line_error(self):
        """(distance to the line, heading error line - car) at the nearest waypoint."""
        line = self.line_ref
        x, y, yaw = self.pose
        i, dist = line.locate(x, y)
        a, b = line.xy[(i - 1) % line.n], line.xy[(i + 1) % line.n]
        psi = math.atan2(b[1] - a[1], b[0] - a[0])
        return dist, (psi - yaw + math.pi) % (2.0 * math.pi) - math.pi

    def _rejoin(self, now):
        """After a collision, a reverse or a large heading error: follow the LiDAR centre path (biased
        towards the line's direction) at low speed until the car is back on the line and aligned."""
        p = self.p
        dist, he = self._line_error()
        if not self.rejoin:
            # never hand a fast car to MPPI: above rejoin_max_v the line tracker brakes first
            if self.coll_pending or (abs(he) > p.rejoin_he and max(self.v, 0.0) < p.rejoin_max_v):
                self.rejoin, self.rejoin_t0, self.rejoin_ok_since = True, now, None
                self.log(f"rejoin: dist={dist:.2f} he={he:.2f}")
            else:
                return None
        if dist < p.rejoin_ok_dist and abs(he) < p.rejoin_ok_he:
            if self.rejoin_ok_since is None:
                self.rejoin_ok_since = now
        else:
            self.rejoin_ok_since = None
        done = self.rejoin_ok_since is not None and now - self.rejoin_ok_since > p.rejoin_hold
        if done or now - self.rejoin_t0 > p.rejoin_max:
            self.rejoin = False
            self.mppi.reset()
            self.log(f"rejoin done ({'aligned' if done else 'timeout'})")
            return None
        self._ref_name = "rejoin"
        ref = ridge_path(self.grid, p, p.rejoin_v * max(self.slow, 0.6), hint=he)
        return self.mppi.solve(self.grid, ref, max(self.v, 0.0), self.d_cmd, now)

    def _reverse_steer(self, r, ang):
        """Steering while reversing. Reversing with the wheels turned left swings the nose right."""
        if self.line_ref is not None and self.pose is not None:
            dist, he = self._line_error()
            if abs(he) > 0.15 and dist < self.p.line_lost_dist:
                return -0.4 * math.copysign(1.0, he)      # swing the nose towards the line direction
        fl = np.nanmin(np.where((ang > 0.0) & (ang < 1.0) & np.isfinite(r), r, 99.0))
        fr = np.nanmin(np.where((ang < 0.0) & (ang > -1.0) & np.isfinite(r), r, 99.0))
        return 0.4 if fl < fr else -0.4                   # swing the nose away from the nearer wall

    def _start_reverse(self, r, ang, now, why):
        p = self.p
        x, y = self.pose[:2] if self.pose is not None else (0.0, 0.0)
        same = (self.rev_spot is not None and now - self.rev_spot[2] < 15.0
                and math.hypot(x - self.rev_spot[0], y - self.rev_spot[1]) < p.rev_same_spot)
        self.rev_count = self.rev_count + 1 if same else 1
        self.rev_spot = (x, y, now)
        sgn = self._reverse_steer(r, ang)
        # repeats at the same spot: 1 steer, 2 straight, 3 other way, 4 straight, ...
        k = (self.rev_count - 1) % 4
        sgn = (sgn, 0.0, -sgn, 0.0)[k]
        self.rev_steer = sgn
        dur = p.rev_time + p.rev_time_step * min(self.rev_count - 1, 4) + max(self.v, 0.0) / 8.0
        self.rev_until = now + dur
        # back straight out first: turning the wheels while touching the wall swings a corner into it
        self.rev_straight_until = now + 0.35 * dur + max(self.v, 0.0) / 8.0
        self.stuck_since = None
        self.coll_pending = False
        if self.line_ref is not None:
            self.rejoin, self.rejoin_t0, self.rejoin_ok_since = True, self.rev_until, None
        self.mppi.reset()
        self.log(f"{why}: reversing (#{self.rev_count}, steer {sgn:+.1f})")
        return 0.0, -1.0

    def _recovery(self, steer, speed, r, ang, now):
        p = self.p
        if now < self.rev_until:
            return (0.0 if now < self.rev_straight_until else self.rev_steer), -1.0
        # any wall contact: stop pushing at once (brake, back out straight, then rejoin the line).
        # Driving on while touching is what turned one contact into a burst of collisions.
        # (a flag that stays set for > 4 s is treated as stale, in case the simulator latches it)
        touching = self.in_collision and now - self.coll_t0 < 4.0
        if (self.coll_pending or touching) and now - self.t_start > 0.5:
            return self._start_reverse(r, ang, now, "collision")
        # stuck = not moving, whatever the planner commands (a stopped car for 30 s is a DNF)
        if abs(self.v) < 0.12 and now - self.t_start > 3.0:
            if self.stuck_since is None:
                self.stuck_since = now
            elif now - self.stuck_since > p.rev_stuck_time:
                return self._start_reverse(r, ang, now, "stuck")
        else:
            self.stuck_since = None
            # never ask for a standstill when the way ahead is free
            if speed < 0.6 and now - self.t_start > 3.0 and arc_free_distance(self.grid, steer, self.p) > 0.8:
                speed = 0.6
        return steer, speed
