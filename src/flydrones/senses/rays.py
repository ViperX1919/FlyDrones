"""Ray distances -> fly-eye features.

Same output as :class:`Retina` (a :class:`VisualFrame` with one feature grid per eye),
but computed from geometry instead of pixels. The input is the sensor snapshot of the
BeamNG "LLM Drive" mod: a fan of ray distances from the front bumper, the car's speed
and yaw rate, and the distances to the road edges.

For a point at distance ``d`` and bearing ``a`` (0 = straight ahead) seen from a car
moving forward at speed ``v`` and turning at yaw rate ``w``:

* it sweeps across the eye front-to-back at ``v * sin|a| / d`` (translational optic flow);
  turning adds ``w`` on the eye on the outside of the turn and removes it on the inside
* if it lies in the corridor the car is about to sweep, the car reaches it after ``d * cos(a) / v``
  seconds; ``1 / time-to-contact`` of the nearest such point is the looming signal

These are the quantities T4/T5 and LPLC2 extract from an image, so the brain gets the
signal it would get from a perfect eye, without the screen-capture problems (untextured
walls, HDR, HUD, the ground always expanding).

``road_walls`` treats the road edges as walls, so leaving the road looks like driving
at a wall and the nearer edge produces the stronger flow.
"""

from __future__ import annotations

import math

import numpy as np

from .retina import FEATURES, EyeFeatures, VisualFrame


class RayRetina:
    def __init__(self, grid: tuple[int, int] = (6, 8), flow_sat_dps: float = 120.0, loom_tau_on: float = 0.4,
                 loom_tau_full: float = 1.5, loom_smooth: float = 0.5, road_walls: bool = True,
                 min_dist: float = 0.3, brightness: float = 0.5, rotation_flow: bool = False, corridor_m: float = 1.2,
                 guide_gain: float = 0.0, guide_sat_deg: float = 30.0, road_wall_flow: bool = False,
                 guide_left_boost: float = 1.0, guide_floor: float = 0.0, guide_dead_deg: float = 0.5,
                 flow_speed_cap_ms: float = 0.0):
        self.rows, self.cols = int(grid[0]), int(grid[1])
        self.flow_sat = math.radians(float(flow_sat_dps))  # rad/s of image motion that saturates a motion channel
        self.flow_speed_cap = float(flow_speed_cap_ms)  # m/s above which scenery flow stops growing (0 = no cap)
        self.loom_tau_on = float(loom_tau_on)  # 1/s where looming starts (time-to-contact 1 / this)
        self.loom_tau_full = float(loom_tau_full)  # 1/s where looming saturates
        self.loom_smooth = float(loom_smooth)  # EMA factor per frame, 1 = none
        self.road_walls = bool(road_walls)  # road edges can be hit (looming)
        self.road_wall_flow = bool(road_wall_flow)  # ... and also sweep across the eyes like real walls
        self.min_dist = float(min_dist)
        self.brightness = float(brightness)  # rays carry no luminance: photoreceptors get a constant
        # False = the flow from the car's own turning is cancelled before it reaches the eyes (an efference
        # copy, as flies do during their own saccades). With the DNg02 read-out, one-sided front-to-back
        # flow steers away from that side: right for avoiding walls, but self-reinforcing for one's own turn.
        self.rotation_flow = bool(rotation_flow)
        self.corridor = float(corridor_m)  # half-width of the path the car sweeps, plus a margin
        # Road guidance as an optic-flow illusion (the same trick as the hand gestures): when the road
        # ahead lies to the right, the fly is shown front-to-back flow on its LEFT eye, as if a wall
        # were sliding past on that side, and its own steering turns it away from it - right, toward
        # the road. guide_gain = strength of that flow (0 = off) at a bearing of guide_sat_deg or more.
        # One-sided on purpose: adding the matching back-to-front flow on the other eye (a full
        # rotation illusion) cancels left turns in this brain. guide_left_boost scales the flow used
        # for left turns, which the DNg02 read-out answers more weakly than right turns.
        self.guide_gain = float(guide_gain)
        self.guide_sat = float(guide_sat_deg)
        self.guide_left_boost = float(guide_left_boost)
        # "Road influence", changeable while driving: the bearing is multiplied by this before it becomes
        # a pull. Above 1 a small bearing (a wide, fast bend) already pulls hard; 0 = the road is ignored.
        # The pull itself stays within -1..1, the range the read-out was calibrated on.
        self.guide_scale = 1.0
        self.guide_floor = min(float(guide_floor), self.guide_gain)  # flow shown for the smallest pull
        self.guide_dead = float(guide_dead_deg) / max(self.guide_sat, 1e-6)  # bearings below this count as straight on
        self.last_guide = 0.0
        # bearing of each eye column's centre, in degrees from straight ahead (0..90), nasal to temporal
        self.col_deg = (np.arange(self.cols) + 0.5) * 90.0 / self.cols
        self._inv_tau = {"L": 0.0, "R": 0.0}
        self.prev_loom = {"L": 0.0, "R": 0.0}
        self.last_inv_tau = {"L": 0.0, "R": 0.0}

    @classmethod
    def from_config(cls, cfg: dict) -> RayRetina:
        v = cfg.get("vision", {})
        r = cfg.get("rays", {})
        return cls(tuple(v.get("grid", (6, 8))), r.get("flow_sat_dps", 120.0), r.get("loom_tau_on", 0.4),
                   r.get("loom_tau_full", 1.5), r.get("loom_smooth", 0.5), r.get("road_walls", True),
                   r.get("min_dist", 0.3), r.get("brightness", 0.5), r.get("rotation_flow", False),
                   r.get("corridor_m", 1.2), r.get("guide_gain", 0.0), r.get("guide_sat_deg", 30.0),
                   r.get("road_wall_flow", False), r.get("guide_left_boost", 1.0), r.get("guide_floor", 0.0),
                   r.get("guide_dead_deg", 0.5), r.get("flow_speed_cap_ms", 0.0))

    def guidance(self, sense: dict, v: float) -> float:
        """-1..1: how hard the road ahead pulls to the right (negative = left). Zero unless driving forward."""
        road = sense.get("road") or {}
        if self.guide_gain <= 0 or not road.get("available") or "aheadBearingDeg" not in road or v < 0.5:
            return 0.0
        return float(np.clip(float(road["aheadBearingDeg"]) * self.guide_scale / self.guide_sat, -1.0, 1.0))

    def reset(self) -> None:
        self._inv_tau = {"L": 0.0, "R": 0.0}
        self.prev_loom = {"L": 0.0, "R": 0.0}

    def _wall_distance(self, bearing_deg: np.ndarray, road: dict) -> np.ndarray:
        """Distance along each bearing to the road edge it points at (inf if it runs along the road)."""
        # the car points headingErrorDeg to the right of the road, so a bearing's angle to the road is the sum
        s = np.sin(np.radians(bearing_deg + float(road.get("headingErrorDeg", 0.0))))
        right = max(float(road.get("rightEdge", 0.0)), self.min_dist)
        left = max(float(road.get("leftEdge", 0.0)), self.min_dist)
        with np.errstate(divide="ignore"):
            return np.where(s > 1e-3, right / s, np.where(s < -1e-3, left / -s, np.inf))

    def distances(self, sense: dict, road_walls: bool | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Obstacle distance at every eye column: (left eye, right eye), nasal to temporal."""
        road_walls = self.road_walls if road_walls is None else road_walls
        rays = sense.get("rays") or []
        reach = float(sense.get("rayRange", 100.0))
        if not rays:
            far = np.full(self.cols, np.inf)
            return far, far.copy()
        ang = np.array([r["angle"] for r in rays], dtype=np.float64)
        dist = np.array([r["dist"] if r.get("hit", "none") != "none" else np.inf for r in rays], dtype=np.float64)
        order = np.argsort(ang)
        ang, dist = ang[order], np.minimum(dist[order], reach * 10)  # finite so the interpolation is defined
        out = []
        for sign in (-1.0, 1.0):
            bearing = sign * self.col_deg
            d = np.interp(bearing, ang, dist)
            d[d >= reach] = np.inf  # nothing within range
            road = sense.get("road") or {}
            if road_walls and road.get("available") and road.get("onRoad"):
                d = np.minimum(d, self._wall_distance(bearing, road))
            out.append(np.maximum(d, self.min_dist))
        return out[0], out[1]

    def encode(self, sense: dict | None, dt: float = 0.05) -> VisualFrame:
        if not sense:
            zero = np.zeros((self.rows, self.cols), np.float32)
            return VisualFrame({e: EyeFeatures({f: zero for f in FEATURES}) for e in "LR"})
        veh = sense.get("vehicle") or {}
        v = float(veh.get("forwardKmh", 0.0)) / 3.6  # m/s, negative when rolling backwards
        yaw_true = math.radians(float(veh.get("yawRateDps", 0.0)))  # rad/s, + = turning right
        yaw = yaw_true if self.rotation_flow else 0.0
        d_l, d_r = self.distances(sense)  # what can be hit: obstacles and, with road_walls, the road edges
        # what moves across the eyes: by default only real obstacles. Road edges on both sides are a
        # constant symmetric flow, and this brain turns right under symmetric flow (measured: +0.15 steer).
        f_l, f_r = (d_l, d_r) if self.road_wall_flow else self.distances(sense, road_walls=False)
        sin_a, cos_a = np.sin(np.radians(self.col_deg)), np.cos(np.radians(self.col_deg))

        self.last_guide = self.guidance(sense, v)
        # one-sided: front-to-back flow on the eye AWAY from the road ahead, nothing on the other.
        # Any pull at all starts at guide_floor: the brain hardly answers weaker flow, and without the
        # floor the car drifts until the pull is big enough to notice, then corrects - a slow weave.
        g = abs(self.last_guide)
        level = self.guide_floor + (self.guide_gain - self.guide_floor) * g if g > self.guide_dead else 0.0
        pull_l = level if self.last_guide > 0 else 0.0
        pull_r = level * self.guide_left_boost if self.last_guide < 0 else 0.0

        eyes: dict[str, EyeFeatures] = {}
        span = max(self.loom_tau_full - self.loom_tau_on, 1e-6)
        # Scenery flow grows with speed, so at 50 km/h a rock face 8 m away flows like a wall 2 m away at
        # walking pace and the fly shies to the far edge of the road. Above flow_speed_cap the flow stops
        # growing: it then says how NEAR things are, not how fast the car is going past them.
        v_flow = min(v, self.flow_speed_cap) if self.flow_speed_cap > 0 else v
        for eye, d, f, turn, illusion in (("L", d_l, f_l, yaw, pull_l), ("R", d_r, f_r, -yaw, pull_r)):
            # turning right sweeps the image left: front-to-back on the left eye, back-to-front on the right
            flow = (v_flow * sin_a / f + turn) / self.flow_sat + illusion
            # only what the car would actually hit looms: points inside the corridor it is about to sweep.
            # A wall running alongside gets nearer along each ray too, but is not on a collision course.
            ahead = np.where(d * sin_a <= self.corridor, d * cos_a, np.inf)
            inv_tau = float(np.max(max(v, 0.0) / np.maximum(ahead, self.min_dist)))
            a = self.loom_smooth
            self._inv_tau[eye] = inv_tau if a >= 1.0 else (1 - a) * self._inv_tau[eye] + a * inv_tau
            loom = float(np.clip((self._inv_tau[eye] - self.loom_tau_on) / span, 0.0, 1.0))
            row = lambda x: np.tile(np.asarray(x, np.float32), (self.rows, 1))  # noqa: E731 - same on every row
            col_order = slice(None, None, -1) if eye == "L" else slice(None)  # grid columns run left to right
            grids = {
                "brightness": np.full((self.rows, self.cols), self.brightness, np.float32),
                "ftb": row(np.clip(flow, 0, 1)[col_order]),
                "btf": row(np.clip(-flow, 0, 1)[col_order]),
                "up": np.zeros((self.rows, self.cols), np.float32),
                "down": np.zeros((self.rows, self.cols), np.float32),
                "loom": np.full((self.rows, self.cols), loom, np.float32),
                "loom_speed": np.full((self.rows, self.cols), np.clip((loom - self.prev_loom[eye]) * 3, 0, 1), np.float32),
            }
            self.prev_loom[eye] = 0.7 * self.prev_loom[eye] + 0.3 * loom
            eyes[eye] = EyeFeatures(grids)
        self.last_inv_tau = dict(self._inv_tau)
        return VisualFrame(eyes, expansion=max(self._inv_tau.values()), rotation=-yaw_true, vertical=0.0)
