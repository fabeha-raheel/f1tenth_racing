"""Learning how hard each part of the track can be driven (practice), and what the race uses.

In this simulator the tyres never saturate, so the useful limit is the car's slip angle: it grows
by ~0.017 rad per m/s^2 of lateral acceleration, and building too much of it on corner entry at
speed is what spins the car. The speed plan limits the steady-state slip per segment.

The track is cut into seg_len-metre segments. Each practice lap is driven with a slip limit (and a
top speed) per segment; every segment records its worst tracking error, smallest body clearance,
largest actual slip and any collision. It is "stable" at that limit if
    error < err_ok, clearance > clear_ok, |slip| < limit + slip_margin and no collision.

  stable   -> the limit is proven for that segment; the next lap tries limit * slip_gain
  unstable -> cap that segment (and fail_back metres before it, where the braking for it happens)
              at fail_factor * the limit that failed; it is not raised again

The race uses, per segment, race_factor * the highest proven slip limit (and proven top speed).
Saved as calib.json after every lap."""
import math

import numpy as np


class Calibration:
    VERSION = 2

    def __init__(self, track_length, p, data=None):
        self.p = p
        self.L = float(track_length)
        self.nseg = max(1, int(math.ceil(self.L / p.seg_len)))
        self.level_s = p.slip0
        self.level_v = p.v_top0
        self.proven = np.zeros(self.nseg)            # best stable slip limit per segment (0 = none)
        self.cap = np.full(self.nseg, np.inf)
        self.proven_v = np.zeros(self.nseg)          # best stable top speed per segment
        self.cap_v = np.full(self.nseg, np.inf)
        self.laps = []
        self.used_s = None
        self.used_v = None
        if data and int(data.get("nseg", -1)) == self.nseg and data.get("version") == self.VERSION:
            self.level_s = float(data.get("level_s", self.level_s))
            self.level_v = float(data.get("level_v", self.level_v))
            self.proven = np.asarray(data["proven"], float)
            self.cap = _arr(data["cap"])
            self.proven_v = np.asarray(data["proven_v"], float)
            self.cap_v = _arr(data["cap_v"])
            self.laps = list(data.get("laps", []))
        self.new_lap()

    # ------------------------------------------------------------ limits used for driving
    def seg_of(self, s):
        return np.clip((np.asarray(s) / self.p.seg_len).astype(int), 0, self.nseg - 1)

    def has_data(self):
        return bool(np.any(self.proven > 0.0))

    def practice_limits(self):
        """Per-segment slip limit and top speed for the next practice lap."""
        p = self.p
        sl = np.minimum(np.minimum(self.level_s, self.cap), p.slip_cap)
        v = np.minimum(np.minimum(self.level_v, self.cap_v), p.v_top)
        return sl, v

    def race_limits(self):
        p = self.p
        sl = np.where(self.proven > 0.0, p.race_factor * self.proven,
                      np.minimum(p.slip_default, 0.85 * self.cap))
        v = np.where(self.proven_v > 0.0, self.proven_v, np.minimum(p.v_top_default, self.cap_v))
        return sl, np.minimum(v, p.v_top)

    # ------------------------------------------------------------ recording
    def new_lap(self):
        self.err = np.zeros(self.nseg)
        self.clr = np.full(self.nseg, 9.0)
        self.hit = np.zeros(self.nseg, dtype=bool)
        self.seen = np.zeros(self.nseg, dtype=bool)
        self.slip = np.zeros(self.nseg)

    def set_used(self, s_seg, v_seg):
        self.used_s = np.broadcast_to(np.asarray(s_seg, float), (self.nseg,)).copy()
        self.used_v = np.broadcast_to(np.asarray(v_seg, float), (self.nseg,)).copy()

    def observe(self, s, err, clr, collided, slip=0.0):
        k = int(self.seg_of(s))
        self.seen[k] = True
        self.err[k] = max(self.err[k], err)
        self.clr[k] = min(self.clr[k], clr)
        self.slip[k] = max(self.slip[k], abs(slip))
        if collided:
            self.hit[k] = True

    def end_lap(self, lap_time, full_lap):
        """Evaluate the lap. Returns a short text summary."""
        p = self.p
        if self.used_s is None:
            self.new_lap()
            return "calibration: no limits recorded"
        stable = (self.seen & ~self.hit & (self.err < p.err_ok) & (self.clr > p.clear_ok)
                  & (self.slip < self.used_s + p.slip_margin))
        bad = self.seen & ~stable
        self.proven = np.where(stable, np.maximum(self.proven, self.used_s), self.proven)
        self.proven_v = np.where(stable, np.maximum(self.proven_v, self.used_v), self.proven_v)
        back = int(math.ceil(p.fail_back / p.seg_len))
        for k in np.nonzero(bad)[0]:
            for j in range(k - back, k + 1):
                jj = j % self.nseg
                self.cap[jj] = min(self.cap[jj], p.fail_factor * self.used_s[k])
                if self.used_v[jj] > p.v_top_default:
                    self.cap_v[jj] = min(self.cap_v[jj], self.used_v[jj] - p.v_top_step_down)
        clean = bool(full_lap and not bad.any())
        if (full_lap or self.seen.mean() > 0.5) and not self.hit.any():
            self.level_s = min(self.level_s * p.slip_gain, p.slip_cap)
            self.level_v = min(self.level_v + p.v_top_step, p.v_top)
        rec = {"time": round(float(lap_time), 2), "full": bool(full_lap), "clean": clean,
               "slip": round(float(np.median(self.used_s)), 3), "v_top": round(float(np.max(self.used_v)), 1),
               "unstable_segments": [int(k) for k in np.nonzero(bad)[0]],
               "max_err": round(float(self.err[self.seen].max(initial=0.0)), 3),
               "min_clear": round(float(self.clr[self.seen].min(initial=9.0)), 3),
               "max_slip": round(float(self.slip[self.seen].max(initial=0.0)), 3)}
        self.laps.append(rec)
        txt = (f"calibration lap: slip {rec['slip']:.2f} v_top {rec['v_top']:.1f} -> "
               f"{'clean' if clean else str(int(bad.sum())) + ' unstable segment(s)'}, "
               f"max err {rec['max_err']:.2f} m, min clearance {rec['min_clear']:.2f} m, "
               f"max slip {rec['max_slip']:.2f}; next slip {self.level_s:.2f}")
        self.new_lap()
        return txt

    def to_json(self):
        return {"version": self.VERSION, "nseg": self.nseg, "seg_len": self.p.seg_len,
                "level_s": self.level_s, "level_v": self.level_v,
                "proven": [round(float(a), 4) for a in self.proven], "cap": _lst(self.cap),
                "proven_v": [round(float(v), 2) for v in self.proven_v], "cap_v": _lst(self.cap_v),
                "laps": self.laps}


def _arr(lst):
    return np.array([np.inf if c is None else float(c) for c in lst])


def _lst(arr):
    return [None if not np.isfinite(c) else round(float(c), 4) for c in arr]
