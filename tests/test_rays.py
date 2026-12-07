"""Ray-based fly eyes, and the fly driving through the LLM Drive mod's tools (fake MCP server)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from flydrones.brain import Brain, load_connectome
from flydrones.car import CarPilot
from flydrones.config import load_config
from flydrones.games.beamng import BeamNGMCP, CarControls, RayCar
from flydrones.senses import RayRetina

ANGLES = [-90, -67.5, -45, -22.5, 0, 22.5, 45, 67.5, 90]


def snapshot(dists=None, speed_kmh=36.0, yaw_dps=0.0, road=None, reach=100.0):
    """A sensor snapshot in the mod's format; ``dists`` maps angle -> distance, everything else is clear."""
    dists = dists or {}
    rays = [{"angle": a, "dist": dists.get(a, reach), "hit": "static" if a in dists else "none"} for a in ANGLES]
    return {"rays": rays, "rayRange": reach, "road": road or {"available": False},
            "vehicle": {"speedKmh": abs(speed_kmh), "forwardKmh": speed_kmh, "yawRateDps": yaw_dps, "gear": "D", "rpm": 2000,
                        "damage": 0}}


def test_open_space_is_quiet():
    v = RayRetina(loom_smooth=1.0).encode(snapshot())
    for eye in "LR":
        assert v.eyes[eye].get("ftb").max() == 0 and v.eyes[eye].get("loom").max() == 0


def test_wall_on_the_left_moves_the_left_eye():
    v = RayRetina(loom_smooth=1.0).encode(snapshot({-90: 3.0, -67.5: 3.2, -45: 4.2}))
    left, right = v.eyes["L"].get("ftb"), v.eyes["R"].get("ftb")
    assert left.max() > 0.5 and right.max() == 0
    assert left[0, 0] > left[0, -1]  # strongest at the outer (temporal) edge of the left eye


def test_flow_speed_cap_makes_flow_about_nearness_not_speed():
    wall = {-90: 6.0, -67.5: 6.5, -45: 8.5}
    slow = RayRetina(flow_speed_cap_ms=3.0).encode(snapshot(wall, speed_kmh=10.8)).eyes["L"].get("ftb")  # 3 m/s
    fast = RayRetina(flow_speed_cap_ms=3.0).encode(snapshot(wall, speed_kmh=72.0)).eyes["L"].get("ftb")
    assert slow.max() > 0 and np.allclose(slow, fast)
    assert RayRetina().encode(snapshot(wall, speed_kmh=72.0)).eyes["L"].get("ftb").max() > 2 * fast.max()


def test_wall_ahead_looms_on_both_eyes_and_only_when_moving():
    wall = {-22.5: 6.5, 0: 6.0, 22.5: 6.5}
    v = RayRetina(loom_smooth=1.0).encode(snapshot(wall, speed_kmh=36.0))  # 10 m/s at 6 m: 0.6 s to contact
    assert v.eyes["L"].get("loom").max() > 0.9 and v.eyes["R"].get("loom").max() > 0.9
    v = RayRetina(loom_smooth=1.0).encode(snapshot(wall, speed_kmh=0.0))
    assert v.eyes["L"].get("loom").max() == 0


def test_turning_right_is_front_to_back_on_the_left_eye():
    v = RayRetina(loom_smooth=1.0, rotation_flow=True).encode(snapshot(speed_kmh=0.0, yaw_dps=60.0))
    assert v.eyes["L"].get("ftb").min() > 0.4 and v.eyes["L"].get("btf").max() == 0
    assert v.eyes["R"].get("btf").min() > 0.4 and v.eyes["R"].get("ftb").max() == 0
    quiet = RayRetina(loom_smooth=1.0).encode(snapshot(speed_kmh=0.0, yaw_dps=60.0))  # default: own turning is cancelled
    assert quiet.eyes["L"].get("ftb").max() == 0 and quiet.eyes["R"].get("btf").max() == 0


def test_road_edges_act_as_walls():
    road = {"available": True, "onRoad": True, "leftEdge": 1.0, "rightEdge": 6.0, "headingErrorDeg": 0.0}
    r = RayRetina(loom_smooth=1.0, road_wall_flow=True)
    d_l, d_r = r.distances(snapshot(road=road))
    assert d_l.min() < 1.1 and 6.0 <= d_r.min() < 6.2  # the wall is where the edge is, nearest abeam
    v = r.encode(snapshot(road=road))
    assert v.eyes["L"].get("ftb").max() > v.eyes["R"].get("ftb").max()
    quiet = RayRetina(loom_smooth=1.0).encode(snapshot(road=road))  # default: edges can be hit but do not flow
    assert quiet.eyes["L"].get("ftb").max() == 0
    # mid-road and straight: the edges run alongside, nothing is on a collision course
    road.update(leftEdge=3.5, rightEdge=3.5, headingErrorDeg=0.0)
    v = RayRetina(loom_smooth=1.0).encode(snapshot(road=road, speed_kmh=60.0))
    assert v.eyes["L"].get("loom").max() == 0 and v.eyes["R"].get("loom").max() == 0
    # heading 30 degrees toward the right edge: it is now in the car's path, nearer on the right eye
    road["headingErrorDeg"] = 30.0
    v = RayRetina(loom_smooth=1.0).encode(snapshot(road=road, speed_kmh=20.0))
    assert v.eyes["R"].get("loom").max() > v.eyes["L"].get("loom").max() > 0
    off = RayRetina(loom_smooth=1.0, road_walls=False).encode(snapshot(road=road, speed_kmh=20.0))
    assert off.eyes["R"].get("loom").max() == 0


def test_road_guidance_is_flow_on_the_eye_away_from_the_road():
    road = {"available": True, "onRoad": True, "leftEdge": 3.5, "rightEdge": 3.5, "headingErrorDeg": 0.0,
            "aheadBearingDeg": 15.0}
    r = RayRetina(loom_smooth=1.0, guide_gain=0.6, guide_sat_deg=30.0)
    v = r.encode(snapshot(road=road))  # road ahead is to the right: a phantom wall slides past on the left
    assert r.last_guide == 0.5
    assert np.allclose(v.eyes["L"].get("ftb"), 0.3)
    assert max(v.eyes["R"].get(f).max() for f in ("ftb", "btf")) == 0 and v.eyes["L"].get("btf").max() == 0
    road["aheadBearingDeg"] = -90.0  # hard left: saturates, mirrored, with the left-turn boost
    v = RayRetina(loom_smooth=1.0, guide_gain=0.4, guide_left_boost=1.5).encode(snapshot(road=road))
    assert np.allclose(v.eyes["R"].get("ftb"), 0.6) and v.eyes["L"].get("ftb").max() == 0
    assert r.encode(snapshot(road=road, speed_kmh=0.0)).eyes["R"].get("ftb").max() == 0  # not while standing still
    # road influence: the same small bearing pulls harder, never past full, and 0 switches the road off
    road["aheadBearingDeg"] = 6.0
    r.guide_scale = 1.0
    r.encode(snapshot(road=road))
    assert r.last_guide == pytest.approx(0.2)
    r.guide_scale = 3.0
    r.encode(snapshot(road=road))
    assert r.last_guide == pytest.approx(0.6)
    r.guide_scale = 10.0
    r.encode(snapshot(road=road))
    assert r.last_guide == 1.0
    r.guide_scale = 0.0
    assert r.encode(snapshot(road=road)).eyes["L"].get("ftb").max() == 0


class FakeMod:
    def __init__(self):
        self.controls = None
        self.calls = []


@pytest.fixture
def mod():
    game = FakeMod()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            m = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if m.get("method") == "ping":
                res = {}
            else:
                name, args = m["params"]["name"], m["params"]["arguments"]
                game.calls.append(name)
                if name == "llm_drive":
                    game.controls = args
                res = {"content": [{"type": "text", "text": json.dumps(snapshot({0: 20.0}))}], "isError": False}
            body = json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": res}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield game, srv.server_address[1]
    srv.shutdown()


def test_ray_car_sends_one_call_and_reads_state(mod):
    game, port = mod
    car = RayCar(BeamNGMCP(port=port))
    st = car.send(CarControls(steering=2.0, throttle=0.4, brake=-1))
    assert game.controls == {"steering": 1.0, "throttle": 0.4, "brake": 0.0}  # clipped
    assert game.calls == ["llm_drive"] and st.ok and st.speed_kmh == 36.0
    assert len(car.sense()["rays"]) == len(ANGLES)


def test_stop_requested_in_game_stops_the_driver_once(mod):
    game, port = mod
    car = RayCar(BeamNGMCP(port=port))
    stop = json.dumps({**snapshot(), "stopRequested": True})
    with pytest.raises(KeyboardInterrupt):
        car._parse_sense(stop)
    car._parse_sense(stop)  # the hand-back after the stop must be able to keep talking to the mod
    assert car.state.ok


def test_in_game_settings_override_the_config_live(mod):
    game, port = mod
    cfg = load_config(None, {"brain": {"source": "minifly"}, "vision": {"source": "rays"},
                             "car": {"target_speed_kmh": 30, "bend_slow": 0.5, "lookahead": {"base_m": 10, "time_s": 1.2}}})
    pilot = CarPilot(Brain(load_connectome("minifly"), cfg), RayCar(BeamNGMCP(port=port)), cfg)
    base = (pilot.bend_slow, pilot.max_throttle, pilot.overspeed_kmh)
    pilot.car.snapshot = {**snapshot(), "settings": {"targetSpeedKmh": 45, "aggression": 0.3, "steerStrength": 1.5}}
    pilot._apply_game_settings()
    assert (pilot.target_speed, pilot.max_speed_kmh, pilot.steer_scale) == (45.0, 55.0, 1.5)
    assert pilot.lookahead_base == 0.0  # the mod now sets the lookahead from its own menu
    assert np.allclose((pilot.bend_slow, pilot.max_throttle, pilot.overspeed_kmh), base)  # 0.3 = as configured
    pilot.car.snapshot["settings"]["aggression"] = 1.0  # flat out: no slowing for bends, full throttle, brakes late
    pilot._apply_game_settings()
    assert pilot.bend_slow == 0.0 and pilot.max_throttle == 1.0 and pilot.overspeed_kmh == base[2] + 12.0
    pilot.car.snapshot["settings"]["aggression"] = 0.0  # careful: slows more than configured
    pilot._apply_game_settings()
    assert pilot.bend_slow > base[0] and pilot.max_throttle == base[1]
    pilot.car.snapshot = snapshot()  # a mod without the menu settings: nothing changes
    pilot._apply_game_settings()
    assert pilot.target_speed == 45.0


def test_curve_speed_from_the_mod_caps_speed_and_brakes_hard(mod):
    game, port = mod
    cfg = load_config(None, {"brain": {"source": "minifly"}, "vision": {"source": "rays"},
                             "decoder": {"settle_s": 0.0, "cruise": 0.3},
                             "car": {"target_speed_kmh": 200, "max_speed_kmh": 210, "slew_per_s": 100, "curve_speed": True}})
    brain = Brain(load_connectome("minifly"), cfg)

    def driver():
        pilot = CarPilot(brain, RayCar(BeamNGMCP(port=port)), cfg)

        def tick_at(kmh, safe, turn_in=100):
            road = {"available": True, "onRoad": True, "leftEdge": 4, "rightEdge": 4, "headingErrorDeg": 0, "aheadBearingDeg": 0}
            if safe is not None:
                road.update(safeSpeedKmh=safe, curveAheadM=120, curveRadiusM=30, turnInM=turn_in)
            pilot.car.snapshot = snapshot(speed_kmh=kmh, road=road)
            pilot.car._parse_sense(json.dumps(pilot.car.snapshot))
            return pilot.tick(0.0, 0.05).controls, pilot

        return tick_at

    c, _ = driver()(150, None)  # no curve in the way: keeps accelerating toward 200
    assert c.throttle > 0 and c.brake == 0

    at = driver()
    c, _ = at(150, 90)          # must be down to 90 already: everything on the brakes
    assert c.throttle == 0 and c.brake == 1.0
    for _ in range(20):         # nearly there, cap steady: the zone stays open on a light brake, no on-off dabbing
        c, _ = at(96, 90)
    assert 0.3 <= c.brake < 0.45
    for _ in range(20):         # under the cap: braking over, accelerating again but only toward 90
        c, _ = at(80, 90)
    assert c.brake == 0 and 0 < c.throttle <= 0.5

    # approaching a curve: the cap falls 15 km/h per second and the car is exactly on it. It must already be
    # braking at about half (15 of the 30 km/h/s a full brake gives), not waiting until it is over.
    at, speed = driver(), 150.0
    for _ in range(40):
        speed -= 15 * 0.05
        c, _ = at(speed, speed)
    assert c.throttle == 0 and 0.4 <= c.brake <= 0.6

    # a hair over the cap is not a braking zone: lift off, nothing else
    at = driver()
    for _ in range(10):
        c, _ = at(93, 90)
    assert c.brake == 0 and c.throttle == 0

    # inside the bend (turn-in passed): 5 over just lifts, 12 over brakes
    at = driver()
    for _ in range(10):
        c, _ = at(95, 90, turn_in=0)
    assert c.brake == 0 and c.throttle == 0
    for _ in range(10):
        c, _ = at(102, 90, turn_in=0)
    assert c.brake > 0.5

    # far below the cap, a fast-falling cap is nothing to brake for (the stop-start bug seen live)
    at, cap = driver(), 190.0
    for _ in range(20):
        cap -= 25 * 0.05
        c, _ = at(36, cap)
    assert c.brake == 0 and c.throttle > 0

    # the bend opens up: the cap jumps from 60 to 200 but the car's own target climbs gradually
    at = driver()
    at(60, 60)
    for _ in range(20):         # one second later
        c, pilot = at(60, 200)
    assert c.throttle > 0 and 80 <= pilot._cap <= 90


def test_paused_from_the_game_sends_nothing_and_does_not_back_out(mod):
    game, port = mod
    cfg = load_config(None, {"brain": {"source": "minifly"}, "vision": {"source": "rays"},
                             "decoder": {"settle_s": 0.0, "cruise": 0.3},
                             "car": {"slew_per_s": 100, "unstick": {"after_s": 0.2, "reverse_s": 2.0}}})
    pilot = CarPilot(Brain(load_connectome("minifly"), cfg), RayCar(BeamNGMCP(port=port)), cfg)

    def tick(paused):
        pilot.car.snapshot = {**snapshot(speed_kmh=0.0), **({"paused": True} if paused else {})}
        pilot.car._parse_sense(json.dumps(pilot.car.snapshot))
        return pilot.tick(0.0, 0.05)

    for _ in range(20):  # a second standing still while paused: would normally count as stuck
        info = tick(paused=True)
    assert (info.controls.steering, info.controls.throttle, info.controls.brake, info.controls.reverse) == (0, 0, 0, False)
    assert info.note == "paused"
    info = tick(paused=False)  # resumed: drives off forwards, no pent-up "backing out"
    assert info.note != "backing out" and not info.controls.reverse and info.controls.throttle > 0


def test_curve_speed_is_off_by_default(mod):
    game, port = mod
    cfg = load_config(None, {"brain": {"source": "minifly"}, "vision": {"source": "rays"},
                             "decoder": {"settle_s": 0.0, "cruise": 0.3},
                             "car": {"target_speed_kmh": 200, "max_speed_kmh": 210, "slew_per_s": 100}})
    pilot = CarPilot(Brain(load_connectome("minifly"), cfg), RayCar(BeamNGMCP(port=port)), cfg)
    road = {"available": True, "onRoad": True, "leftEdge": 4, "rightEdge": 4, "headingErrorDeg": 0, "aheadBearingDeg": 0,
            "safeSpeedKmh": 90, "curveAheadM": 120, "curveRadiusM": 30, "turnInM": 100}
    pilot.car.snapshot = snapshot(speed_kmh=150, road=road)
    pilot.car._parse_sense(json.dumps(pilot.car.snapshot))
    c = pilot.tick(0.0, 0.05).controls
    assert c.brake == 0 and c.throttle > 0  # the mod's curve speed is ignored: plain cruise toward the target


def test_steering_is_scaled_down_at_speed(mod):
    game, port = mod

    def steer_at(kmh):
        cfg = load_config(None, {"brain": {"source": "minifly"}, "vision": {"source": "rays"},
                                 "decoder": {"settle_s": 0.0, "cruise": 0.3},
                                 "car": {"slew_per_s": 1000, "max_steer": 1.0, "steer_speed_ref_kmh": 60, "steer_speed_power": 1.5,
                                         "unstick": {"after_s": 3.0, "steer": 0.5}}})
        pilot = CarPilot(Brain(load_connectome("minifly"), cfg), RayCar(BeamNGMCP(port=port)), cfg)
        pilot.car._parse_sense(json.dumps(snapshot(speed_kmh=kmh)))
        pilot.decoder.update = lambda rates, dt: type("C", (), {"yaw": 0.8, "forward": 0.3, "note": "", "escape": False})()
        return pilot.tick(0.0, 0.05).controls.steering

    assert steer_at(30) == pytest.approx(0.8) and steer_at(60) == pytest.approx(0.8)  # untouched up to the reference speed
    assert steer_at(120) == pytest.approx(0.8 * 0.5**1.5)
    assert steer_at(240) == pytest.approx(0.8 * 0.25**1.5)


def test_fly_drives_on_rays(mod):
    game, port = mod
    cfg = load_config(None, {"brain": {"source": "minifly"}, "vision": {"source": "rays"},
                             "decoder": {"settle_s": 0.2, "cruise": 0.3}})
    brain = Brain(load_connectome("minifly"), cfg)
    pilot = CarPilot(brain, RayCar(BeamNGMCP(port=port)), cfg)
    pilot.warmup(0.25, 0.05)
    for k in range(10):
        info = pilot.tick(k * 0.05, 0.05)
    assert info.frame is None and np.isfinite(info.controls.steering)
    assert -1 <= info.controls.steering <= 1 and 0 <= info.controls.throttle <= 1 and 0 <= info.controls.brake <= 1
    assert set(game.calls) <= {"llm_sense", "llm_drive"}
