"""BeamNG.drive as the fly's world: screen capture in, pedals and steering out.

Talks to the game only through BeamNG's own MCP server (v0.39+, enable it in
Options > Advanced > "Enable MCP server"; it listens on 127.0.0.1:29292) and
reads pixels with a read-only screen capture. No mods, no game files touched.

The MCP server also exposes file and Lua tools. This client refuses every tool
that is not on ``ALLOWED_TOOLS`` so it cannot modify the game install or the
user folder, even by accident.
"""

from __future__ import annotations

import http.client
import json
import time
from dataclasses import dataclass

import numpy as np

# read-only queries and driving inputs only - never fs / lua / scene / spawn tools
ALLOWED_TOOLS = frozenset({
    "inject_input",          # steering / throttle / brake
    "get_electrics",         # speed, rpm, gear ... (read-only)
    "get_status",
    "get_player_vehicle_id",
    "get_vehicle",
    "get_position",
    "get_simulation_state",
    "set_simulation_speed",  # slow motion if the brain cannot keep up
    "pause_physics",
    "resume_physics",
    "step_physics",
    "set_camera",            # e.g. hood / driver view for the fly
    "get_camera_state",
    "recover_vehicle",       # put the car back on its wheels (same as the in-game recovery key)
    "llm_sense",             # LLM Drive mod: ray distances, road edges, speed (read-only)
    "llm_drive",             # LLM Drive mod: steering / throttle / brake in one call, returns llm_sense
})

BASE_PORT = 29292
PORT_TRIES = 20


class MCPError(RuntimeError):
    pass


class BeamNGMCP:
    """Minimal JSON-RPC client for BeamNG's built-in MCP server."""

    def __init__(self, host: str = "127.0.0.1", port: int | None = None, timeout: float = 2.0):
        self.host = host
        self.timeout = timeout
        self.port = port or self._find_port()
        self._conn: http.client.HTTPConnection | None = None
        self._id = 0

    def _find_port(self) -> int:
        # The game binds the next free port if 29292 is taken. It answers once per rendered frame, so
        # while it is loading a level or reloading its UI a reply can take seconds: be patient with a
        # port that accepts the connection, and come back for a second and third look before giving up.
        for attempt in range(3):
            for p in range(BASE_PORT, BASE_PORT + PORT_TRIES):
                try:
                    c = http.client.HTTPConnection(self.host, p, timeout=0.5 if attempt == 0 else 5.0)
                    c.request("POST", "/mcp", json.dumps({"jsonrpc": "2.0", "id": 0, "method": "ping"}),
                              {"Content-Type": "application/json"})
                    if c.getresponse().status == 200:
                        c.close()
                        return p
                except ConnectionRefusedError:
                    continue  # nothing listening on this port
                except OSError:
                    if attempt == 0:
                        continue
                    time.sleep(1.0)  # listening but slow to answer: the game is busy
            time.sleep(1.0)
        raise MCPError(
            "BeamNG MCP server not found on 127.0.0.1:29292-29311. Start BeamNG.drive (v0.39+) and enable "
            "Options > Advanced > 'Enable MCP server'."
        )

    def _post(self, payload) -> object:
        body = json.dumps(payload)
        for attempt in (0, 1):
            try:
                if self._conn is None:
                    self._conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
                self._conn.request("POST", "/mcp", body, {"Content-Type": "application/json"})
                r = self._conn.getresponse()
                data = r.read()
                return json.loads(data) if data else None
            except (OSError, http.client.HTTPException):
                if self._conn is not None:
                    self._conn.close()
                self._conn = None
                if attempt:
                    raise
        return None

    def _rpc(self, name: str, args: dict | None) -> dict:
        if name not in ALLOWED_TOOLS:
            raise MCPError(f"tool {name!r} is not on the FlyDrones allow-list")
        self._id += 1
        return {"jsonrpc": "2.0", "id": self._id, "method": "tools/call", "params": {"name": name, "arguments": args or {}}}

    @staticmethod
    def _text(resp: dict) -> str:
        if "error" in resp:
            raise MCPError(resp["error"].get("message", str(resp["error"])))
        res = resp.get("result", {})
        text = "".join(c.get("text", "") for c in res.get("content", []) if c.get("type") == "text")
        if res.get("isError"):
            raise MCPError(text)
        return text

    def call(self, tool: str, **args) -> str:
        return self._text(self._post(self._rpc(tool, args)))

    def call_many(self, calls: list[tuple[str, dict]]) -> list[str]:
        """Several tool calls in one HTTP round trip (JSON-RPC batch)."""
        reqs = [self._rpc(n, a) for n, a in calls]
        resp = self._post(reqs) or []
        by_id = {r.get("id"): r for r in resp}
        return [self._text(by_id[q["id"]]) for q in reqs]

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


class WindowCapture:
    """Read-only grab of the BeamNG window's client area (falls back to the primary monitor).

    Uses DXGI desktop duplication (``dxcam``, ~5 ms) when available, else ``mss``.
    The default crop drops the top toolbar and the bottom gauges, which would
    otherwise look like motion to the fly.
    """

    def __init__(self, title: str = "BeamNG.drive", crop: tuple[float, float, float, float] | None = (0.0, 0.12, 1.0, 0.72),
                 max_width: int = 320):
        import mss

        self._sct = mss.MSS() if hasattr(mss, "MSS") else mss.mss()
        self.title = title
        self.crop = crop  # (left, top, right, bottom) as fractions of the window
        self.max_width = int(max_width)
        self._rect = None
        self._rect_t = 0.0
        self._last = None
        self._last_region = None
        try:
            import dxcam

            self._dx = dxcam.create(output_color="BGR")
        except Exception:  # noqa: BLE001 - no dxcam / no DXGI output: use mss
            self._dx = None

    def _window_rect(self) -> dict:
        now = time.monotonic()
        if self._rect is not None and now - self._rect_t < 1.0:
            return self._rect
        rect = None
        try:
            import win32gui

            found = []

            def cb(h, _):
                if win32gui.IsWindowVisible(h) and self.title.lower() in win32gui.GetWindowText(h).lower():
                    found.append(h)

            win32gui.EnumWindows(cb, None)
            if found:
                hwnd = found[0]
                left, top, right, bottom = win32gui.GetClientRect(hwnd)
                x0, y0 = win32gui.ClientToScreen(hwnd, (left, top))
                w, h = right - left, bottom - top
                if w > 16 and h > 16:
                    rect = {"left": x0, "top": y0, "width": w, "height": h}
        except Exception:  # noqa: BLE001 - no pywin32 / window gone: use the monitor
            rect = None
        if rect is None:
            m = self._sct.monitors[1]
            rect = {"left": m["left"], "top": m["top"], "width": m["width"], "height": m["height"]}
        if self.crop:
            cl, ct, cr, cb_ = self.crop
            rect = {"left": rect["left"] + int(cl * rect["width"]), "top": rect["top"] + int(ct * rect["height"]),
                    "width": int((cr - cl) * rect["width"]), "height": int((cb_ - ct) * rect["height"])}
        self._rect, self._rect_t = rect, now
        return rect

    def _grab_full(self) -> np.ndarray:
        r = self._window_rect()
        if self._dx is not None:
            region = (r["left"], r["top"], r["left"] + r["width"], r["top"] + r["height"])
            f = self._dx.grab(region=region)
            if f is None:  # DXGI only returns a frame when the screen changed
                if self._last is not None and self._last_region == region:
                    return self._last
                f = self._dx.grab(region=region)
            if f is not None:
                self._last, self._last_region = f, region
                return f
        return np.asarray(self._sct.grab(r))[..., :3]

    def grab(self) -> np.ndarray:
        """BGR uint8 frame, downsampled so its width is about ``max_width`` pixels."""
        f = self._grab_full()
        step = max(1, f.shape[1] // self.max_width)
        return np.ascontiguousarray(f[::step, ::step])

    def close(self) -> None:
        self._sct.close()
        if self._dx is not None:
            try:
                self._dx.release()
            except Exception:  # noqa: BLE001
                pass


@dataclass
class CarState:
    t: float = 0.0
    speed_kmh: float = 0.0
    gear: str = ""
    rpm: float = 0.0
    damage: float = 0.0
    ok: bool = False


@dataclass
class CarControls:
    steering: float = 0.0  # -1 (left) .. +1 (right)
    throttle: float = 0.0  # 0..1
    brake: float = 0.0  # 0..1
    reverse: bool = False  # drive backwards (RayCar only; the screen-capture car ignores it)

    def clipped(self) -> CarControls:
        return CarControls(float(np.clip(self.steering, -1, 1)), float(np.clip(self.throttle, 0, 1)),
                           float(np.clip(self.brake, 0, 1)), bool(self.reverse))


class BeamNGCar:
    """The player's car in a running BeamNG.drive session."""

    def __init__(self, mcp: BeamNGMCP | None = None, capture: WindowCapture | None = None):
        self.mcp = mcp or BeamNGMCP()
        self.capture = capture or WindowCapture()
        self.state = CarState()
        self.last = CarControls()

    def frame(self) -> np.ndarray:
        return self.capture.grab()

    def send(self, c: CarControls, poll_state: bool = True) -> CarState:
        c = c.clipped()
        # BeamNG steering: -1 = left, +1 = right (same convention as our yaw)
        calls = [
            ("inject_input", {"event": "steering", "value": round(c.steering, 4)}),
            ("inject_input", {"event": "throttle", "value": round(c.throttle, 4)}),
            ("inject_input", {"event": "brake", "value": round(c.brake, 4)}),
        ]
        if poll_state:
            calls.append(("get_electrics", {"keys": ["wheelspeed", "airspeed", "gear", "rpm"]}))
        out = self.mcp.call_many(calls)
        self.last = c
        if poll_state:
            self._parse_electrics(out[-1])
        return self.state

    def poll(self) -> tuple[CarState, dict[str, float]]:
        """Read-only: car state and the human driver's own inputs (sends nothing to the car)."""
        text = self.mcp.call("get_electrics", keys=["wheelspeed", "airspeed", "gear", "rpm",
                                                    "steering_input", "throttle_input", "brake_input"])
        e = self._parse_electrics(text) or {}
        user = {k: float(e.get(f"{k}_input", 0.0) or 0.0) for k in ("steering", "throttle", "brake")}
        return self.state, user

    def _parse_electrics(self, text: str) -> dict | None:
        # async on the game side: the reply carries the previous request's values
        try:
            e = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return None
        if isinstance(e, str):
            try:
                e = json.loads(e)
            except json.JSONDecodeError:
                return None
        if not isinstance(e, dict):
            return None
        spd = e.get("wheelspeed", e.get("airspeed", 0.0)) or 0.0
        self.state = CarState(t=time.monotonic(), speed_kmh=float(spd) * 3.6, gear=str(e.get("gear", "")),
                              rpm=float(e.get("rpm", 0.0) or 0.0), ok=True)
        return e

    def release(self, timeout_s: float = 6.0) -> None:
        """Hand the car back: brake until it has stopped, then let go of every input.

        The brake is released as soon as the car stands still, because BeamNG's
        automatic gearbox turns a held brake at standstill into reverse.
        """
        try:
            t0 = time.monotonic()
            while time.monotonic() - t0 < timeout_s:
                st = self.send(CarControls(0.0, 0.0, 1.0))
                if st.ok and st.speed_kmh < 1.5 and time.monotonic() - t0 > 0.3:
                    break
                time.sleep(0.05)
            self.mcp.call_many([("inject_input", {"event": "throttle", "value": 0}),
                                ("inject_input", {"event": "steering", "value": 0}),
                                ("inject_input", {"event": "brake", "value": 0})])
        except (MCPError, OSError):
            pass

    def close(self) -> None:
        self.release()
        self.mcp.close()
        self.capture.close()


class RayCar(BeamNGCar):
    """The player's car, sensed through the "LLM Drive" mod's rays instead of the screen.

    Needs the mod installed in BeamNG (it adds the ``llm_sense`` / ``llm_drive`` MCP tools).
    One ``llm_drive`` call per tick both applies the controls and returns the next snapshot.
    The mod holds a stopped car on the parking brake, so braking never selects reverse.
    """

    def __init__(self, mcp: BeamNGMCP | None = None):
        self.mcp = mcp or BeamNGMCP()
        self.capture = None
        self.state = CarState()
        self.last = CarControls()
        self.snapshot: dict = {}
        self.lookahead_m = 0.0  # how far along the road the mod should put the aim point (0 = its own setting)
        self._stop_seen = False  # the mod's in-game Stop button was pressed
        self.viz: dict | None = None  # extra data for the mod's HUD (set by the pilot, sent with the next command)

    def frame(self) -> None:
        return None

    def sense(self) -> dict:
        """The latest sensor snapshot; fetched on first use, then refreshed by every send()."""
        if not self.snapshot:
            self._parse_sense(self.mcp.call("llm_sense"))
        return self.snapshot

    def send(self, c: CarControls, poll_state: bool = True) -> CarState:
        c = c.clipped()
        args = {"steering": round(c.steering, 4), "throttle": round(c.throttle, 4), "brake": round(c.brake, 4)}
        if c.reverse:
            args["reverse"] = True
        if self.lookahead_m:
            args["lookahead"] = round(self.lookahead_m, 1)
        if self.viz is not None:  # passed through by the mod to its Fly Brain HUD app
            args["viz"], self.viz = self.viz, None
        self._parse_sense(self.mcp.call("llm_drive", **args))
        self.last = c
        return self.state

    def poll(self) -> tuple[CarState, dict[str, float]]:
        """Read-only: fresh snapshot and the human driver's own inputs (sends nothing to the car)."""
        self._parse_sense(self.mcp.call("llm_sense"))
        v = self.snapshot.get("vehicle", {})
        user = {k: float(v.get(f"{k}Actual", 0.0) or 0.0) for k in ("steering", "throttle", "brake")}
        return self.state, user

    def _parse_sense(self, text: str) -> None:
        try:
            s = json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return
        if not isinstance(s, dict) or "vehicle" not in s:
            return
        self.snapshot = s
        if s.get("stopRequested") and not self._stop_seen:
            self._stop_seen = True  # once: the hand-back that follows also talks to the mod
            raise KeyboardInterrupt("stop requested in game")
        v = s["vehicle"]
        self.state = CarState(t=time.monotonic(), speed_kmh=float(v.get("speedKmh", 0.0)), gear=str(v.get("gear", "")),
                              rpm=float(v.get("rpm", 0.0) or 0.0), damage=float(v.get("damage", 0.0) or 0.0), ok=True)

    def release(self, timeout_s: float = 6.0) -> None:
        """Hand the car back: brake until it has stopped, then let go of every input."""
        try:
            t0 = time.monotonic()
            while time.monotonic() - t0 < timeout_s:
                st = self.send(CarControls(0.0, 0.0, 1.0))
                if st.ok and st.speed_kmh < 1.5 and time.monotonic() - t0 > 0.3:
                    break
                time.sleep(0.05)
            self.send(CarControls(0.0, 0.0, 0.0))
        except (MCPError, OSError):
            pass

    def close(self) -> None:
        self.release()
        self.mcp.close()
