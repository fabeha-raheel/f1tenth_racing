"""Learning how fast each part of the track can be driven (practice), and what the race uses.

The track is cut into seg_len-metre segments. Each lap is driven with a lateral-acceleration limit
per segment and a top speed. For every segment the lap records the worst tracking error, the
smallest body clearance and any collision. A segment is "stable" at that limit if
error < err_ok, clearance > clear_ok and no collision.

  (and slip angle < slip_bad)
  stable   -> remember the limit as proven for that segment; next lap tries a_lat * a_lat_gain
  unstable -> cap that segment (and fail_back metres before it, where braking starts) at
              fail_factor * the limit that failed; it is not raised again

The top speed is learned the same way, per segment. The race uses, per segment, race_factor *
the highest proven lateral acceleration and top speed. Saved as calib.json after every lap."""
import math

import numpy as np


class Calibration:
    def __init__(self, track_length, p, data=None):
        self.p = p
        self.L = float(track_length)
        self.nseg = max(1, int(math.ceil(self.L / p.seg_len)))
        self.level_a = p.a_lat0
        self.level_v = p.v_top0
        self.proven = np.zeros(self.nseg)            # best stable a_lat per segment (0 = none)
        self.cap = np.full(self.nseg, np.inf)
        self.proven_v = np.zeros(self.nseg)          # best stable top speed per segment
        self.cap_v = np.full(self.nseg, np.inf)
        self.laps = []
        self.used_a = None
        self.used_v = None
        if data and int(data.get("nseg", -1)) == self.nseg:
            self.level_a = float(data.get("level_a", self.level_a))
            self.level_v = float(data.get("level_v", self.level_v))
            self.proven = np.asarray(data["proven"], float)
            self.cap = np.array([np.inf if c is None else float(c) for c in data["cap"]])
            self.proven_v = np.asarray(data.get("proven_v", np.zeros(self.nseg)), float)
            self.cap_v = np.array([np.inf if c is None else float(c) for c in data.get("cap_v", [None] * self.nseg)])
            self.laps = list(data.get("laps", []))
        self.new_lap()

    # ------------------------------------------------------------ limits used for driving
    def seg_of(self, s):
        return np.clip((np.asarray(s) / self.p.seg_len).astype(int), 0, self.nseg - 1)

    def practice_limits(self):
        """Per-segment a_lat and top speed for the next practice lap."""
        a = np.minimum(np.minimum(self.level_a, self.cap), self.p.a_lat_cap)
        v = np.minimum(np.minimum(self.level_v, self.cap_v), self.p.v_top)
        return a, v

    def race_limits(self):
        p = self.p
        a = np.where(self.proven > 0.0, p.race_factor * self.proven,
                     np.minimum(p.a_lat_default, 0.85 * self.cap))
        v = np.where(self.proven_v > 0.0, p.race_factor * self.proven_v,
                     np.minimum(p.v_top_default, self.cap_v))
        return a, np.minimum(v, p.v_top)

    # ------------------------------------------------------------ recording
    def new_lap(self):
        self.err = np.zeros(self.nseg)
        self.clr = np.full(self.nseg, 9.0)
        self.hit = np.zeros(self.nseg, dtype=bool)
        self.seen = np.zeros(self.nseg, dtype=bool)
        self.slip = np.zeros(self.nseg)

    def set_used(self, a_seg, v_seg):
        self.used_a = np.array(a_seg, float)
        self.used_v = np.broadcast_to(np.asarray(v_seg, float), (self.nseg,)).copy()

    def observe(self, s, err, clr, collided, slip=0.0):
        k = int(self.seg_of(s))
        self.seen[k] = True
        self.slip[k] = max(self.slip[k], abs(slip))
        self.err[k] = max(self.err[k], err)
        self.clr[k] = min(self.clr[k], clr)
        if collided:
            self.hit[k] = True

    def end_lap(self, lap_time, full_lap):
        """Evaluate the lap. Returns a short text summary."""
        p = self.p
        if self.used_a is None:
            self.new_lap()
            return "calibration: no limits recorded"
        stable = self.seen & ~self.hit & (self.err < p.err_ok) & (self.clr > p.clear_ok) & (self.slip < p.slip_bad)
        bad = self.seen & ~stable
        self.proven = np.where(stable, np.maximum(self.proven, self.used_a), self.proven)
        self.proven_v = np.where(stable, np.maximum(self.proven_v, self.used_v), self.proven_v)
        back = int(math.ceil(p.fail_back / p.seg_len))
        for k in np.nonzero(bad)[0]:
            for j in range(k - back, k + 1):
                jj = j % self.nseg
                self.cap[jj] = min(self.cap[jj], p.fail_factor * self.used_a[k])
                self.cap_v[jj] = min(self.cap_v[jj], self.used_v[jj] - p.v_top_step)
        clean = bool(full_lap and not bad.any())
        if (full_lap or self.seen.mean() > 0.5) and not self.hit.any():
            self.level_a = min(self.level_a * p.a_lat_gain, p.a_lat_cap)
            self.level_v = min(self.level_v + p.v_top_step, p.v_top)
        self.laps.append({"time": round(float(lap_time), 2), "full": bool(full_lap), "clean": clean,
                          "a_lat": round(float(np.median(self.used_a)), 2), "v_top": round(float(np.max(self.used_v)), 1),
                          "unstable_segments": [int(k) for k in np.nonzero(bad)[0]],
                          "max_err": round(float(self.err[self.seen].max(initial=0.0)), 3),
                          "min_clear": round(float(self.clr[self.seen].min(initial=9.0)), 3)})
        txt = (f"calibration lap: a_lat {np.median(self.used_a):.1f} v_top {np.max(self.used_v):.1f} -> "
               f"{'clean' if clean else str(int(bad.sum())) + ' unstable segment(s)'}, "
               f"max err {self.laps[-1]['max_err']:.2f} m, min clearance {self.laps[-1]['min_clear']:.2f} m; "
               f"next a_lat {self.level_a:.1f} v_top {self.level_v:.1f}")
        self.new_lap()
        return txt

    def to_json(self):
        return {"nseg": self.nseg, "seg_len": self.p.seg_len, "level_a": self.level_a, "level_v": self.level_v,
                "proven": [round(float(a), 3) for a in self.proven],
                "cap": [None if not np.isfinite(c) else round(float(c), 3) for c in self.cap],
                "proven_v": [round(float(v), 2) for v in self.proven_v],
                "cap_v": [None if not np.isfinite(c) else round(float(c), 2) for c in self.cap_v],
                "laps": self.laps}
