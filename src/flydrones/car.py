"""A fruit fly in the driver's seat: game frames -> fly eyes -> brain -> steering / pedals.

Mapping (the brain itself is never changed):

    steering  <- the decoder's yaw axis (DNg02 right - left, DNp03 looming saccades)
    throttle  <- cruise speed you choose, cut by looming-driven caution
    brake     <- looming caution (DNp03 / DNp01) and full stop on a giant-fiber escape

A small speed limiter and slew-rate limit sit between the brain and the car.
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass, field

import numpy as np

from .brain import Brain
from .games.beamng import BeamNGCar, CarControls, CarState
from .motor import MotorDecoder
from .senses import InputEncoder, RayRetina, Retina


@dataclass
class CarTick:
    t: float
    frame: np.ndarray | None
    rates: dict[str, float]
    controls: CarControls
    state: CarState
    rtf: float
    brain_ms: float
    loop_ms: float
    escape: bool = False
    note: str = ""
    extra: dict = field(default_factory=dict)


class CarPilot:
    def __init__(self, brain: Brain, car: BeamNGCar, cfg: dict):
        self.brain = brain
        self.car = car
        self.cfg = cfg
        c = cfg.get("car", {})
        self.steer_gain = float(c.get("steer_gain", 1.0))
        self.steer_cubic = float(c.get("steer_cubic", 0.0))  # fitted read-out only: extra steering ~ output cubed
        self.steer_scale = 1.0  # rays: "steering strength" from the mod's in-game menu
        self.steer_speed_ref = float(c.get("steer_speed_ref_kmh", 0.0))  # above this speed steering is scaled down (0 = off)
        self.steer_speed_power = float(c.get("steer_speed_power", 1.5))  # by (ref / speed) ** this
        self.max_steer = float(c.get("max_steer", 0.8))
        self.max_throttle = float(c.get("max_throttle", 0.5))
        self.max_speed_kmh = float(c.get("max_speed_kmh", 50.0))
        self.brake_gain = float(c.get("brake_gain", 1.0))
        self.slew = float(c.get("slew_per_s", 3.0))
        # which controls come from the fitted read-out; the rest use cruise control + looming reflex
        self.readout_controls = set(c.get("readout_controls", ["steering", "throttle", "brake"]))
        self.target_speed = float(c.get("target_speed_kmh", 40.0))
        self.cruise_gain = float(c.get("cruise_gain", 0.05))
        self.bend_slow = float(c.get("bend_slow", 0.0))  # rays: fraction of target speed shed at full road pull
        self.bend_full_deg = float(c.get("bend_full_deg", 60.0))  # rays: road turning this much further on = full slow-down
        self.overspeed_kmh = float(c.get("overspeed_kmh", 8.0))  # rays: this far over target -> light brake
        self.overspeed_brake = float(c.get("overspeed_brake", 0.3))
        self.curve_speed = bool(c.get("curve_speed", False))  # rays: experimental curve-speed cap and braking zones
        self.curve_brake_reach = float(c.get("curve_brake_reach_kmh", 5.0))  # the falling cap counts once within this of it
        self.curve_brake_gain = float(c.get("curve_brake_gain", 0.06))  # extra brake per km/h over the curve speed
        self.curve_brake_full = float(c.get("curve_brake_full_kmh_s", 30.0))  # slowing rate (km/h per s) that full brake gives
        self.curve_brake_on = float(c.get("curve_brake_on", 0.25))  # braking starts when this much brake is called for ...
        self.curve_brake_off = float(c.get("curve_brake_off", 0.08))  # ... and ends when it is down to this ...
        self.curve_brake_min_s = float(c.get("curve_brake_min_s", 0.5))  # ... and has lasted at least this long
        self.in_bend_tolerance = float(c.get("in_bend_tolerance_kmh", 8.0))  # in a bend: only brake if this far over
        self.curve_lift_kmh = float(c.get("curve_lift_kmh", 1.5))  # over the cap by this, not braking: lift off
        self.curve_cap_rise = float(c.get("curve_cap_rise_kmh_s", 25.0))  # the cap rises at most this fast
        self._safe_prev: float | None = None
        self._safe_fall = 0.0
        self._cap: float | None = None
        self._braking = False
        self._brake_t = 0.0
        # the config-file values, kept so the in-game "aggression" setting can scale from them
        self._base_bend_slow, self._base_max_throttle, self._base_overspeed_kmh = self.bend_slow, self.max_throttle, self.overspeed_kmh
        la = c.get("lookahead", {}) or {}  # rays: aim point distance = base_m + time_s * speed (0 = the mod's setting)
        self.lookahead_base = float(la.get("base_m", 0.0))
        self.lookahead_time = float(la.get("time_s", 0.0))
        # pedal logic: below coast_threshold drive normally, between the thresholds coast
        # (no gas, no brake), above brake_threshold brake. Never gas and brake together.
        self.coast_threshold = float(c.get("coast_threshold", 0.0))
        self.brake_threshold = float(c.get("brake_threshold", 0.0))
        self.escape_brake = float(c.get("escape_brake", 1.0))
        # looming reflexes read straight from the escape neurons (DNp01 giant fibre + DNp03):
        # one side firing -> saccade away from it; both sides -> threat ahead -> brake
        self.saccade_gain = float(c.get("saccade_gain", 0.0))  # steering per Hz of left-right difference
        self.frontal_hz = float(c.get("frontal_escape_hz", 0.0))  # 0 = use the decoder's escape reflex
        self.escape_hold_s = float(c.get("escape_hold_s", 0.0))  # threat must last this long to brake; shorter = coast
        self.saccade_smooth = float(c.get("saccade_smooth", 1.0))  # EMA of the left-right escape difference
        self.saccade_min_hz = float(c.get("saccade_min_hz", 1.0))
        self._threat_s = 0.0
        self._sacc = 0.0
        v = cfg.get("vision", {})
        self.ego_max = float(v.get("ego_expansion_max", 0.0))  # corollary discharge from car speed
        self.ego_sat = float(v.get("ego_speed_sat_kmh", 35.0))
        # vision.source: "screen" = fly eyes on the captured game window, "rays" = the LLM Drive mod's ray fan
        self.rays = v.get("source", "screen") == "rays"
        self.retina = RayRetina.from_config(cfg) if self.rays else Retina.from_config(cfg)
        self.encoder = InputEncoder(brain.connectome, cfg)
        self.decoder = MotorDecoder(cfg)
        self.readout = None
        if c.get("readout_file"):
            from .drive_readout import DNFeatures, DriveReadout

            self.feats = DNFeatures(brain)
            self.readout = DriveReadout(c["readout_file"], self.feats)
            print(f"using fitted read-out {c['readout_file']}: " +
                  ", ".join(f"{k} R^2={v.get('cv_r2')}" for k, v in self.readout.report.items()))
        # Backing out of a dead end (rays only). Engineered, not read from the brain: the moonwalker
        # neurons (MDN) that make a real fly walk backwards stay silent in this model. after_s = 0 turns it off.
        u = c.get("unstick", {}) or {}
        self.unstick_after = float(u.get("after_s", 0.0))  # crawling below slow_kmh for this long = stuck
        self.unstick_slow_kmh = float(u.get("slow_kmh", 6.0))
        self.unstick_reverse_s = float(u.get("reverse_s", 2.0))
        self.unstick_throttle = float(u.get("throttle", 0.35))
        self.unstick_steer = float(u.get("steer", 0.6))
        self._slow_s = 0.0
        self._reverse_left = 0.0
        self._reverse_steer = 0.0
        self._out = CarControls()
        self.history: list[dict] = []
        # Live brain picture for the mod's Fly Brain HUD app (rays only). Optional: without the layout
        # file from `flydrones export-brain-view` nothing is sent and driving is unaffected.
        self.brain_view = None
        view = c.get("brain_view")
        if self.rays and view:
            from pathlib import Path

            if Path(view).is_file():
                from .viz.brain_view import BrainView

                self.brain_view = BrainView(view, brain.connectome.n)
                print(f"sending live brain activity for {self.brain_view.idx.size} neurons ({view})")
            else:
                print(f"no brain-view layout at {view}; run `flydrones export-brain-view --out {view}` to enable the HUD app")

    def _open_side(self) -> float:
        """+1 if the way on is to the right, -1 if to the left: the road ahead if known, else the clearer side."""
        sense = self.car.sense()
        road = sense.get("road") or {}
        bearing = float(road.get("aheadBearingDeg", 0.0)) if road.get("available") else 0.0
        if abs(bearing) > 5.0:
            return 1.0 if bearing > 0 else -1.0
        rays = sense.get("rays") or []
        left = [r["dist"] for r in rays if r["angle"] < 0]
        right = [r["dist"] for r in rays if r["angle"] > 0]
        return 1.0 if sum(right) / max(len(right), 1) >= sum(left) / max(len(left), 1) else -1.0

    def _apply_game_settings(self) -> None:
        """Driving style set in the mod's in-game menu overrides the config file, live."""
        st = self.car.sense().get("settings")
        if not isinstance(st, dict):
            return
        if "targetSpeedKmh" in st:
            self.target_speed = float(st["targetSpeedKmh"])
            self.max_speed_kmh = self.target_speed + 10.0
        if "aggression" in st:
            # 0.3 is the tuned default (the config-file values); below it more careful, above it the fly
            # slows less for bends, tolerates more overspeed before braking and uses more throttle
            a = float(np.clip(st["aggression"], 0.0, 1.0))
            extra = max(0.0, a - 0.3) / 0.7
            self.bend_slow = self._base_bend_slow * (1.0 - a) / 0.7
            self.max_throttle = self._base_max_throttle + (1.0 - self._base_max_throttle) * extra
            self.overspeed_kmh = self._base_overspeed_kmh + 12.0 * extra
        if "steerStrength" in st:
            self.steer_scale = float(st["steerStrength"])
        if "roadInfluence" in st:
            self.retina.guide_scale = max(float(st["roadInfluence"]), 0.0)
        self.lookahead_base = 0.0  # the mod works out the lookahead from its own menu settings

    def _road_log(self) -> dict:
        road = self.car.sense().get("road") or {}
        return {"guide": self.retina.last_guide, "road_ahead_deg": road.get("aheadBearingDeg", ""),
                "road_left_m": road.get("leftEdge", ""), "road_right_m": road.get("rightEdge", ""),
                "road_heading_deg": road.get("headingErrorDeg", ""), "on_road": road.get("onRoad", ""),
                "safe_kmh": road.get("safeSpeedKmh", ""), "curve_ahead_m": road.get("curveAheadM", ""),
                "curve_radius_m": road.get("curveRadiusM", ""), "turn_in_m": road.get("turnInM", "")}

    def _unstick(self, dt: float) -> float | None:
        """Steering to hold while backing out, or None when not backing out."""
        if not self.rays or self.unstick_after <= 0 or not self.car.state.ok:
            return None
        if self._reverse_left > 0:
            self._reverse_left -= dt
            return self._reverse_steer
        self._slow_s = self._slow_s + dt if self.car.state.speed_kmh < self.unstick_slow_kmh else 0.0
        if self._slow_s >= self.unstick_after:
            self._slow_s = 0.0
            self._reverse_left = self.unstick_reverse_s
            # reversing with the wheel turned left swings the nose right
            self._reverse_steer = -self.unstick_steer * self._open_side()
            return self._reverse_steer
        return None

    def ego(self) -> float:
        """Expansion the fly should expect from the car's own forward motion."""
        if not self.car.state.ok or self.ego_max <= 0:
            return 0.0
        return self.ego_max * min(max(self.car.state.speed_kmh, 0.0) / self.ego_sat, 1.0)

    def see(self, dt: float):
        """What reaches the fly this tick: (frame for the dashboard, eye features, yaw rate for the halteres)."""
        if self.rays:
            sense = self.car.sense()
            return None, self.retina.encode(sense, dt=dt), float(sense.get("vehicle", {}).get("yawRateDps", 0.0))
        frame = self.car.frame()
        return frame, self.retina.encode(frame, self.ego(), dt=dt), 0.0

    def _limit(self, target: CarControls, dt: float) -> CarControls:
        step = self.slew * dt
        cur = self._out
        mv = lambda a, b: a + float(np.clip(b - a, -step, step))  # noqa: E731
        self._out = CarControls(mv(cur.steering, target.steering), mv(cur.throttle, target.throttle), mv(cur.brake, target.brake),
                                target.reverse)
        return self._out

    def warmup(self, seconds: float, dt: float) -> None:
        """Brain settles while the car is held still; the decoder measures resting rates."""
        t = 0.0
        while t < seconds:
            _, vision, yaw_dps = self.see(dt)
            rates = self.brain.tick(self.encoder.encode(vision, yaw_dps), ms=dt * 1000.0)
            self.decoder.update(rates, dt)
            # no brake while stopped: BeamNG's automatic gearbox turns a held brake into reverse
            self.car.send(CarControls(0.0, 0.0, 0.0), poll_state=False)
            t += dt

    def tick(self, t: float, dt: float) -> CarTick:
        t0 = time.perf_counter()
        frame, vision, yaw_dps = self.see(dt)
        if self.rays:
            self._apply_game_settings()
        rates = self.brain.tick(self.encoder.encode(vision, yaw_dps), ms=dt * 1000.0)
        brain_ms = self.brain.net.t_ms
        cmd = self.decoder.update(rates, dt)

        # literature-guided default mapping
        caution = float(np.clip(self.decoder.brake_level * self.brake_gain, 0.0, 1.0))
        steer = float(np.clip(cmd.yaw * self.steer_gain, -self.max_steer, self.max_steer))
        throttle = float(np.clip(cmd.forward, 0.0, self.max_throttle))
        brake = caution
        if self.readout is not None:  # learned from watching a human drive
            y = self.readout(self.feats.update(self.brain.last_counts, dt * 1000.0))
            if "steering" in self.readout_controls:
                # progressive: gentle around straight ahead (smooth on straights), firmer for a big pull (bends)
                s = y["steering"]
                steer = float(np.clip((s * self.steer_gain + s**3 * self.steer_cubic) * self.steer_scale,
                                      -self.max_steer, self.max_steer))
            if "throttle" in self.readout_controls:
                throttle = float(np.clip(y["throttle"], 0.0, self.max_throttle))
            elif self.car.state.ok:  # cruise control toward target speed, eased off by the fly's caution
                err = self.target_speed - self.car.state.speed_kmh
                throttle = float(np.clip(self.cruise_gain * err, 0.0, self.max_throttle)) * (1.0 - caution)
            if "brake" in self.readout_controls:
                brake = float(np.clip(y["brake"] * self.brake_gain, 0.0, 1.0))
        note = cmd.note
        escape = cmd.escape
        if self.frontal_hz > 0:
            gl = rates.get("DNp01_L", 0.0) + rates.get("DNp03_L", 0.0)
            gr = rates.get("DNp01_R", 0.0) + rates.get("DNp03_R", 0.0)
            threat = min(rates.get("DNp01_L", 0.0), rates.get("DNp01_R", 0.0)) >= self.frontal_hz
            self._threat_s = self._threat_s + dt if threat else 0.0
            escape = threat and self._threat_s >= self.escape_hold_s
            self._sacc += self.saccade_smooth * ((gl - gr) - self._sacc)
            if self.saccade_gain and not threat and abs(self._sacc) > self.saccade_min_hz:
                steer = float(np.clip(steer + self.saccade_gain * self._sacc, -self.max_steer, self.max_steer))
                note = "saccade " + ("right" if self._sacc > 0 else "left")
            if escape:
                note = "threat ahead: brake"
            elif threat:  # brief flinch: foot off the gas, no brake
                throttle, note = 0.0, "flinch: coasting"
        if self.brake_threshold > 0 and not escape:
            if brake >= self.brake_threshold:  # clearly scared: brake, scaled above the threshold
                brake = (brake - self.brake_threshold) / (1.0 - self.brake_threshold)
                throttle, note = 0.0, "braking"
            elif brake >= self.coast_threshold:  # uneasy: foot off the gas
                throttle, brake, note = 0.0, 0.0, "coasting"
            else:
                brake = 0.0
        if escape:  # giant fiber fired: firm brake
            throttle, brake = 0.0, self.escape_brake
        own_speed = self.readout is not None and "throttle" in self.readout_controls  # the read-out sets the pedals
        if self.rays and not own_speed and self.cruise_gain > 0 and self.car.state.ok and not escape:
            # speed is not the brain's job here either: cruise control, eased off by the fly's caution,
            # slower the harder the road ahead pulls to one side (a bend), with a light brake when well over
            road = self.car.sense().get("road") or {}
            bend = max(abs(self.retina.last_guide), min(abs(float(road.get("bendFarDeg", 0.0))) / self.bend_full_deg, 1.0))
            target = self.target_speed * (1.0 - self.bend_slow * bend)
            if not self.curve_speed:  # plain cruise control toward that target (the default)
                err = target - self.car.state.speed_kmh
                if throttle > 0:
                    throttle = float(np.clip(self.cruise_gain * err, 0.0, self.max_throttle)) * (1.0 - caution)
            else:
                throttle, brake, note, err = self._curve_speed_control(road, target, throttle, brake, note, caution, dt)
            over = -err - self.overspeed_kmh
            if over > 0 and brake <= 0:  # firmer the further over
                throttle, brake = 0.0, float(np.clip(self.overspeed_brake + 0.03 * over, 0.0, 0.7))
                note = note or "over target speed: braking"
        if throttle > 0 and brake > 0:  # one pedal at a time
            if brake >= throttle:
                throttle = 0.0
            else:
                brake = 0.0
        return self._finish_tick(t, dt, t0, frame, vision, rates, brain_ms, steer, throttle, brake, note, escape)

    def _curve_speed_control(self, road, target, throttle, brake, note, caution, dt):
        """Experimental (car.curve_speed): cap the speed by the mod's road.safeSpeedKmh and brake in zones.

        Off by default. In live runs it was worse than the plain cruise control: first it braked in
        short dabs all through the bends, then (with zones) it braked whenever the cap moved, even
        far below it. The second fault is fixed below (braking only counts within reach of the cap),
        but this has not been driven since.
        """
        safe = road.get("safeSpeedKmh")
        safe = float(safe) if safe is not None else None
        in_bend = safe is not None and float(road.get("turnInM", 1.0) or 0.0) <= 0.0
        # how fast that cap is coming down (km/h per second): on the approach to a curve it falls
        # at the rate the car has to slow, so braking at that rate keeps the car ON the cap instead
        # of chasing it from above
        fall = 0.0
        if safe is not None and self._safe_prev is not None and dt > 0:
            fall = float(np.clip((self._safe_prev - safe) / dt, 0.0, self.curve_brake_full))
        self._safe_fall += 0.25 * (fall - self._safe_fall)
        self._safe_prev = safe
        # the cap the car works to may drop at once but only rises gradually, so it does not surge
        # between two bends or the moment a bend opens up
        free = target if safe is None else min(safe, target)
        self._cap = free if self._cap is None else min(free, self._cap + self.curve_cap_rise * dt)
        curve_limited = self._cap < target - 0.5
        target = min(target, self._cap)
        err = target - self.car.state.speed_kmh
        over = -err
        if throttle > 0:
            throttle = float(np.clip(self.cruise_gain * err, 0.0, self.max_throttle)) * (1.0 - caution)
        if curve_limited and brake <= 0:
            # Three phases, each held until it is clearly over rather than toggled tick by tick:
            #   braking zone  - before turn-in, as hard as the falling cap calls for
            #   maintaining   - in the bend: lift off if a little fast, brake only if clearly too fast
            #   taking off    - the cap rises again and the cruise control above accelerates
            # the falling cap only matters once the car is within reach of it: far below, there is
            # nothing to brake for yet however fast the cap is coming down
            near = over > -self.curve_brake_reach
            demand = (self._safe_fall / self.curve_brake_full if near else 0.0) + self.curve_brake_gain * max(over, 0.0)
            if self._braking:
                self._brake_t += dt
                if demand < self.curve_brake_off and self._brake_t >= self.curve_brake_min_s:
                    self._braking = False
            elif demand > self.curve_brake_on and (not in_bend or over > self.in_bend_tolerance):
                self._braking, self._brake_t = True, 0.0
            if self._braking:
                throttle, brake = 0.0, float(np.clip(max(demand, self.curve_brake_off), 0.0, 1.0))
                note = note or f"braking for a curve {road.get('curveAheadM', '?')} m ahead"
            elif over > self.curve_lift_kmh:
                throttle, note = 0.0, note or "lifting for a curve"
        else:
            self._braking = False
        return throttle, brake, note, err

    def _finish_tick(self, t, dt, t0, frame, vision, rates, brain_ms, steer, throttle, brake, note, escape) -> CarTick:
        if self.car.state.ok and self.car.state.speed_kmh > self.max_speed_kmh:
            throttle, note = 0.0, "speed limit"
        if self.car.state.ok and self.car.state.speed_kmh < 2.0 and throttle < 0.05:
            brake = 0.0  # stopped: a held brake would engage reverse
        if self.rays and self.lookahead_base > 0:  # look further down the road the faster the car goes
            self.car.lookahead_m = self.lookahead_base + self.lookahead_time * max(self.car.state.speed_kmh, 0.0) / 3.6
        elif self.rays:
            self.car.lookahead_m = 0.0
        # The same steering angle gives sideways force that grows with speed squared, so what is a gentle
        # correction at 50 km/h is a spin at 150. Above steer_speed_ref the steering is scaled down.
        if self.steer_speed_ref > 0 and self.car.state.ok and self.car.state.speed_kmh > self.steer_speed_ref:
            steer *= (self.steer_speed_ref / self.car.state.speed_kmh) ** self.steer_speed_power
        if self.rays and self.car.sense().get("paused"):
            # Paused from the game: the mod ignores commands and the player has the car. Keep the brain
            # running on what it sees, but forget anything that would make it lurch on resume.
            self._slow_s, self._reverse_left, self._threat_s = 0.0, 0.0, 0.0
            self._out = CarControls()
            steer, throttle, brake, note, back_steer = 0.0, 0.0, 0.0, "paused", None
        else:
            back_steer = self._unstick(dt)
            if back_steer is not None:
                steer, throttle, brake, note = back_steer, self.unstick_throttle, 0.0, "backing out"
        out = self._limit(CarControls(steer, throttle, brake, back_steer is not None), dt)
        if self.brain_view is not None:  # ride along with the command: what fired this tick, for the HUD app
            self.car.viz = {"bits": self.brain_view.frame(self.brain.last_counts), "note": note}
        state = self.car.send(out)
        loop_ms = (time.perf_counter() - t0) * 1000.0
        self.history.append({"t": round(t, 3), "steer": out.steering, "throttle": out.throttle, "brake": out.brake,
                             "speed_kmh": state.speed_kmh, "escape": escape, "note": note, "rtf": self.brain.realtime_factor,
                             "loop_ms": loop_ms, **{f"hz_{k}": v for k, v in rates.items() if k.startswith("DN")},
                             "expansion": vision.expansion, "rotation": vision.rotation,
                             **(self._road_log() if self.rays else {})})
        return CarTick(t, frame, rates, out, state, self.brain.realtime_factor, brain_ms, loop_ms, escape, note)


def drive(pilot: CarPilot, seconds: float | None = None, hz: float = 20.0, on_tick=None, log_path: str | None = None) -> None:
    dt_target = 1.0 / hz
    try:
        pilot.car.release()  # start from a standstill, whatever the car was doing
        print(f"warming up the brain for {pilot.decoder.settle_s:.1f} s...")
        pilot.warmup(pilot.decoder.settle_s + 0.1, dt_target)
        print("the fly has the wheel. Ctrl+C to take it back.")
        t0 = last = time.monotonic()
        k = 0
        while seconds is None or time.monotonic() - t0 < seconds:
            now = time.monotonic()
            dt = min(0.2, max(1e-3, now - last))
            last = now
            info = pilot.tick(now - t0, dt)
            if on_tick and on_tick(info) is False:
                break
            if k % max(1, int(hz)) == 0:
                r = info.rates
                print(f"t={info.t:6.1f}s  steer={info.controls.steering:+.2f} thr={info.controls.throttle:.2f} "
                      f"brk={info.controls.brake:.2f}  {info.state.speed_kmh:5.1f} km/h  "
                      f"DNg02 L/R={r.get('DNg02_L', 0):5.1f}/{r.get('DNg02_R', 0):5.1f} Hz  "
                      f"brain {info.rtf:4.1f}x  loop {info.loop_ms:4.0f} ms  {info.note}")
            k += 1
            sleep = dt_target - (time.monotonic() - now)
            if sleep > 0:
                time.sleep(sleep)
    except KeyboardInterrupt as stop:
        print(f"\n{stop or 'Ctrl+C'} -> braking and handing the car back")
    finally:
        pilot.car.close()
        if log_path and pilot.history:
            with open(log_path, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(pilot.history[0].keys()))
                w.writeheader()
                w.writerows(pilot.history)
            print(f"log -> {log_path}")
