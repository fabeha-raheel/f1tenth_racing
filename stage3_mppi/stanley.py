"""Stanley tracker (+ curvature feed-forward) on the saved line, and a LiDAR free-distance check."""
import math

import numpy as np


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def stanley_command(line, pose, v, scale, p):
    """line: LineRef. Returns (steer, speed) or None if the car is too far from the line."""
    x, y, yaw = pose
    fx, fy = x + p.wheelbase * math.cos(yaw), y + p.wheelbase * math.sin(yaw)
    i, dist = line.locate(fx, fy)
    if dist > p.line_lost_dist:
        return None
    n = line.n
    xy = line.xy
    a, b, c = xy[(i - 2) % n], xy[i], xy[(i + 2) % n]
    psi = math.atan2(xy[(i + 1) % n][1] - xy[(i - 1) % n][1], xy[(i + 1) % n][0] - xy[(i - 1) % n][0])
    he = _wrap(psi - yaw)
    cte = -math.sin(psi) * (fx - b[0]) + math.cos(psi) * (fy - b[1])   # + : car is left of the line
    steer = he - math.atan2(p.stanley_k * cte, max(abs(v), p.stanley_soft))
    # curvature feed-forward (signed, + = left turn)
    ab, bc, ac = b - a, c - b, c - a
    cross = ab[0] * bc[1] - ab[1] * bc[0]
    den = math.hypot(*ab) * math.hypot(*bc) * math.hypot(*ac) + 1e-9
    steer += p.stanley_ff * math.atan(p.wheelbase * 2.0 * cross / den)
    steer = float(np.clip(steer, -p.steer_max, p.steer_max))
    # speed: slowest point of the profile over the next ~0.5 s of travel (starts braking early)
    ahead = max(2, int(0.5 * max(v, 1.0) / p.line_ds) + 1)
    vprof = float(np.min(line.v[(i + np.arange(ahead)) % n]))
    return steer, vprof * scale


def arc_free_distance(grid, steer, p, max_dist=6.0):
    """How far the car can drive on a constant-steering arc before the LiDAR costmap says collision."""
    s = np.arange(0.3, max_dist, 0.15)
    R = p.wheelbase / math.tan(steer) if abs(steer) > 1e-3 else 1e9
    th = s / R
    if abs(steer) > 1e-3:
        px, py = R * np.sin(th), R * (1.0 - np.cos(th))
    else:
        px, py = s, np.zeros_like(s)
    mind = np.full(len(s), 1e9)
    for o in p.circle_offsets:
        mind = np.minimum(mind, grid.clearance(px + o * np.cos(th), py + o * np.sin(th)))
    bad = np.nonzero(mind - p.car_radius < 0.03)[0]
    return float(s[bad[0]]) if len(bad) else max_dist
