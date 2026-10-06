"""BeamNG adapter against a fake MCP server that speaks the game's JSON-RPC protocol."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from flydrones.brain import Brain, load_connectome
from flydrones.car import CarPilot
from flydrones.config import load_config
from flydrones.games.beamng import BeamNGCar, BeamNGMCP, CarControls, MCPError


class FakeGame:
    def __init__(self):
        self.inputs = {}
        self.calls = []


def _server(game: FakeGame):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            msg = json.loads(self.rfile.read(int(self.headers["Content-Length"])))

            def one(m):
                if m.get("method") == "ping":
                    return {"jsonrpc": "2.0", "id": m["id"], "result": {}}
                name, args = m["params"]["name"], m["params"]["arguments"]
                game.calls.append(name)
                if name == "inject_input":
                    game.inputs[args["event"]] = args["value"]
                    text = "sent"
                elif name == "get_electrics":
                    text = json.dumps({"wheelspeed": 10.0, "gear": "D", "rpm": 2000})
                else:
                    text = "{}"
                return {"jsonrpc": "2.0", "id": m["id"], "result": {"content": [{"type": "text", "text": text}], "isError": False}}

            out = [one(m) for m in msg] if isinstance(msg, list) else one(msg)
            body = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


class FakeCapture:
    """A textured scene that zooms in: something is approaching."""

    def __init__(self):
        rng = np.random.default_rng(0)
        self.tex = (rng.random((180, 320)) * 255).astype(np.uint8)
        self.k = 0

    def grab(self):
        s = 1.0 + 0.03 * self.k
        self.k += 1
        h, w = self.tex.shape
        ys = ((np.arange(h) - h / 2) / s + h / 2).astype(int).clip(0, h - 1)
        xs = ((np.arange(w) - w / 2) / s + w / 2).astype(int).clip(0, w - 1)
        g = self.tex[np.ix_(ys, xs)]
        return np.repeat(g[..., None], 3, axis=2)

    def close(self):
        pass


@pytest.fixture
def game():
    g = FakeGame()
    srv = _server(g)
    yield g, srv.server_address[1]
    srv.shutdown()


def test_allow_list_blocks_file_and_lua_tools(game):
    _, port = game
    mcp = BeamNGMCP(port=port)
    for bad in ("delete_file", "write_file", "run_lua", "run_lua_vehicle", "rename_file", "delete_object", "load_level"):
        with pytest.raises(MCPError):
            mcp.call(bad)


def test_controls_batch_and_telemetry(game):
    g, port = game
    car = BeamNGCar(BeamNGMCP(port=port), FakeCapture())
    st = car.send(CarControls(steering=2.0, throttle=0.4, brake=-1))
    assert g.inputs == {"steering": 1.0, "throttle": 0.4, "brake": 0.0}  # clipped
    assert st.ok and abs(st.speed_kmh - 36.0) < 1e-6


def test_release_leaves_car_neutral(game, monkeypatch):
    g, port = game
    monkeypatch.setattr("time.sleep", lambda s: None)
    car = BeamNGCar(BeamNGMCP(port=port), FakeCapture())
    car.send(CarControls(0.5, 0.5, 0.0))
    car.release()
    assert g.inputs == {"steering": 0, "throttle": 0, "brake": 0}  # braked (fake car reports 36 km/h) then let go


def test_fly_drives_one_loop(game):
    g, port = game
    cfg = load_config(None, {"brain": {"source": "minifly"}, "decoder": {"settle_s": 0.2, "cruise": 0.3}})
    brain = Brain(load_connectome("minifly"), cfg)
    pilot = CarPilot(brain, BeamNGCar(BeamNGMCP(port=port), FakeCapture()), cfg)
    pilot.warmup(0.25, 0.05)
    for k in range(10):
        info = pilot.tick(k * 0.05, 0.05)
    assert set(g.inputs) == {"steering", "throttle", "brake"}
    assert -1 <= info.controls.steering <= 1 and 0 <= info.controls.throttle <= 1 and 0 <= info.controls.brake <= 1
    assert "get_electrics" in g.calls and not any(c in g.calls for c in ("run_lua", "delete_file", "write_file"))
