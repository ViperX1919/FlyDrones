"""Learn how the fly should drive: watch a human, fit a linear read-out.

1. ``flydrones record-drive``: you drive, the frozen fly brain watches the same
   screen. Every tick we store the firing rate of every descending-neuron type
   (the brain's output channels to the body) and your steering / throttle / brake.
2. ``flydrones fit-drive``: ridge regression from those rates to your controls,
   validated on held-out time blocks so the score is honest.
3. ``flydrones drive`` with ``car.readout_file`` uses the fitted read-out.

Only the read-out is learned. The connectome and neuron dynamics never change.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .brain import Brain
from .games.beamng import BeamNGCar
from .senses import InputEncoder, Retina

CONTROLS = ("steering", "throttle", "brake")


class DNFeatures:
    """Firing rates of descending neurons, pooled by (cell type, side)."""

    def __init__(self, brain: Brain, superclass: str = "descending_neuron", ema: float = 0.35):
        c = brain.connectome
        if c.superclass is None:
            raise ValueError("this brain has no superclass labels; rebuild it with `flydrones build-brain`")
        idx = np.flatnonzero(c.superclass.astype(str) == superclass)
        keys = [f"{t}_{s}" if s else str(t) for t, s in zip(c.types[idx].astype(str), c.sides[idx].astype(str))]
        self.names = sorted(set(keys))
        pos = {k: i for i, k in enumerate(self.names)}
        self.idx = idx
        self.label = np.array([pos[k] for k in keys], dtype=np.int64)
        self.size = np.bincount(self.label, minlength=len(self.names)).astype(np.float32)
        self.body_ids = c.body_ids[idx].tolist() if c.body_ids is not None else None
        self.ema = float(ema)
        self._state: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.names)

    def reset(self) -> None:
        self._state = None

    def update(self, counts: np.ndarray, ms: float) -> np.ndarray:
        """Spike counts of the last tick -> smoothed per-group rates (Hz)."""
        r = np.bincount(self.label, weights=counts[self.idx], minlength=len(self.names)).astype(np.float32)
        r *= 1000.0 / (ms * self.size)
        self._state = r if self._state is None else (1 - self.ema) * self._state + self.ema * r
        return self._state


def record(brain: Brain, car: BeamNGCar, cfg: dict, out: str | Path, seconds: float, hz: float = 20.0) -> Path:
    """The human drives; the fly watches. Never sends inputs to the car."""
    retina = Retina.from_config(cfg)
    enc = InputEncoder(brain.connectome, cfg)
    feats = DNFeatures(brain)
    dt = 1.0 / hz
    X, Y, S, F = [], [], [], []
    print(f"recording {len(feats)} descending-neuron groups at {hz:.0f} Hz for {seconds:.0f} s - drive!")
    t0 = time.monotonic()
    k = 0
    try:
        while time.monotonic() - t0 < seconds:
            now = time.monotonic()
            frame = car.frame()
            v = cfg.get("vision", {})
            ego = float(v.get("ego_expansion_max", 0.0)) * min(max(car.state.speed_kmh, 0.0) / float(v.get("ego_speed_sat_kmh", 35.0)), 1.0)
            vision = retina.encode(frame, ego if car.state.ok else 0.0, dt=dt)
            brain.tick(enc.encode(vision, 0.0), ms=dt * 1000.0)
            x = feats.update(brain.last_counts, dt * 1000.0)
            st, user = car.poll()
            if st.ok:
                X.append(x.copy())
                Y.append([user["steering"], user["throttle"], user["brake"]])
                S.append(st.speed_kmh)
                F.append(_small_gray(frame))  # the fly's view, so sensory changes can be replayed offline
            if k % int(hz * 5) == 0:
                print(f"  {now - t0:5.0f}s  samples={len(X)}  speed={st.speed_kmh:5.1f} km/h  "
                      f"you: steer={user['steering']:+.2f} thr={user['throttle']:.2f} brk={user['brake']:.2f}  brain {brain.realtime_factor:.1f}x")
            k += 1
            time.sleep(max(0.0, dt - (time.monotonic() - now)))
    except KeyboardInterrupt:
        print("stopped early")
    finally:
        car.mcp.close()
        car.capture.close()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=np.asarray(X, np.float32), Y=np.asarray(Y, np.float32), speed=np.asarray(S, np.float32),
                        names=np.asarray(feats.names), hz=hz, frames=np.asarray(F, np.uint8))
    print(f"saved {len(X)} samples -> {out}")
    return out


RAY_ANGLES = (-90.0, -67.5, -45.0, -22.5, 0.0, 22.5, 45.0, 67.5, 90.0)


def ray_scene(pull: float, kmh: float, walls: dict[int, float], sat_deg: float) -> dict:
    """A synthetic LLM Drive snapshot: road pulling ``pull`` (-1 left .. 1 right), walls alongside at ``walls[side]`` m."""
    rays = []
    for a in RAY_ANGLES:
        d = walls.get(-1 if a < 0 else 1) if abs(a) >= 45 else None
        dist = d / max(abs(float(np.sin(np.radians(a)))), 0.3) if d else 100.0
        rays.append({"angle": a, "dist": dist, "hit": "static" if d else "none"})
    return {"rays": rays, "rayRange": 100.0,
            "road": {"available": True, "onRoad": True, "leftEdge": 4.0, "rightEdge": 4.0, "headingErrorDeg": 0.0,
                     "aheadBearingDeg": pull * sat_deg},
            "vehicle": {"forwardKmh": kmh, "speedKmh": kmh, "yawRateDps": 0.0}}


def calibrate_rays(brain: Brain, cfg: dict, out: str | Path, seconds: float = 600.0, seed: int = 0,
                   wall_weight: float = 0.6, lag: float = 0.35) -> Path:
    """Offline calibration data for ray driving: no game, no human.

    The frozen brain is shown random driving scenes through the ray eyes (road pulling left or
    right, different speeds, walls alongside) and every descending-neuron group is recorded, with
    the steering those scenes call for: toward the road, away from the nearer wall. ``fit`` then
    finds the linear read-out. Reading ~500 neuron groups instead of DNg02 right-minus-left alone
    is what makes the steering signal clean enough to drive smoothly (see docs in beamng_rays.yaml).

    Saved in the same format as ``record`` so ``flydrones fit-drive`` works on it.
    """
    from .senses import RayRetina

    rng = np.random.default_rng(seed)
    hz = float(cfg.get("control", {}).get("hz", 20))
    dt = 1.0 / hz
    retina = RayRetina.from_config(cfg)
    walls_only = RayRetina.from_config({**cfg, "rays": {**cfg.get("rays", {}), "guide_gain": 0.0}})
    enc = InputEncoder(brain.connectome, cfg)
    feats = DNFeatures(brain)
    sat = retina.guide_sat
    X, Y, S = [], [], []
    pull, kmh, walls, hold, target = 0.0, 30.0, {}, 0, 0.0
    steps = int(seconds * hz)
    print(f"calibrating on {seconds:.0f} s of synthetic ray scenes, {len(feats)} descending-neuron groups")
    for k in range(steps):
        if hold <= 0:
            hold = int(rng.uniform(0.3, 2.0) * hz)
            pull = float(np.clip(rng.normal(0.0, 0.45), -1.0, 1.0)) if rng.random() > 0.15 else 0.0
            kmh = float(rng.uniform(10.0, 80.0))
            walls = {}
            if rng.random() < 0.4:
                for side in (-1, 1):
                    if rng.random() < 0.6:
                        walls[side] = float(rng.uniform(4.0, 25.0))
        hold -= 1
        scene = ray_scene(pull, kmh, walls, sat)
        brain.tick(enc.encode(retina.encode(scene, dt=dt), 0.0), ms=dt * 1000.0)
        w = walls_only.encode(scene, dt=dt)  # real walls: steer away from the side with more flow
        avoid = float(w.eyes["L"].get("ftb").mean() - w.eyes["R"].get("ftb").mean())
        want = float(np.clip(pull + wall_weight * avoid, -1.0, 1.0))
        target = (1 - lag) * target + lag * want  # the brain's answer lags the scene by about this much
        X.append(feats.update(brain.last_counts, dt * 1000.0).copy())
        Y.append([target, 0.0, 0.0])
        S.append(kmh)
        if k % int(hz * 60) == 0:
            print(f"  {k / hz:5.0f}s / {seconds:.0f}s  brain {brain.realtime_factor:.1f}x")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=np.asarray(X, np.float32), Y=np.asarray(Y, np.float32), speed=np.asarray(S, np.float32),
                        names=np.asarray(feats.names), hz=hz)
    print(f"saved {len(X)} samples -> {out}")
    return out


def _small_gray(frame: np.ndarray, w: int = 256, h: int = 144) -> np.ndarray:
    from .senses.retina import resize, to_gray

    return (np.clip(resize(to_gray(frame), w, h), 0, 1) * 255).astype(np.uint8)


def replay(brain: Brain, cfg: dict, src: str | Path, out: str | Path) -> Path:
    """Re-run the frozen brain on a recording's saved frames with the CURRENT sensory config."""
    d = np.load(src)
    if "frames" not in d:
        raise SystemExit(f"{src} has no saved frames (recorded before frame saving existed); record again")
    retina = Retina.from_config(cfg)
    enc = InputEncoder(brain.connectome, cfg)
    feats = DNFeatures(brain)
    ms = 1000.0 / float(d["hz"])
    v = cfg.get("vision", {})
    emax, esat = float(v.get("ego_expansion_max", 0.0)), float(v.get("ego_speed_sat_kmh", 35.0))
    X = []
    for k, (f, spd) in enumerate(zip(d["frames"], d["speed"])):
        brain.tick(enc.encode(retina.encode(f, emax * min(max(float(spd), 0.0) / esat, 1.0), dt=ms / 1000.0), 0.0), ms=ms)
        X.append(feats.update(brain.last_counts, ms).copy())
        if k % 1000 == 0:
            print(f"  replay {k}/{len(d['frames'])}  brain {brain.realtime_factor:.1f}x")
    np.savez_compressed(out, X=np.asarray(X, np.float32), Y=d["Y"], speed=d["speed"], names=np.asarray(feats.names),
                        hz=d["hz"], frames=d["frames"])
    print(f"replayed {len(X)} frames -> {out}")
    return Path(out)


def fit(paths: list[str | Path], out: str | Path, ridge: float = 10.0, folds: int = 5) -> dict:
    X = np.concatenate([np.load(p)["X"] for p in paths])
    Y = np.concatenate([np.load(p)["Y"] for p in paths])
    names = [str(n) for n in np.load(paths[0])["names"]]
    if len(X) < 200:
        raise SystemExit(f"only {len(X)} samples - record at least a couple of minutes")
    mu, sd = X.mean(0), X.std(0) + 1e-3
    keep = X.std(0) > 1e-3  # groups that never fire carry no information
    Z = (X[:, keep] - mu[keep]) / sd[keep]

    def solve(Zt, yt):
        A = Zt.T @ Zt + ridge * len(Zt) / 100 * np.eye(Zt.shape[1])
        w = np.linalg.solve(A, Zt.T @ (yt - yt.mean()))
        return w, yt.mean()

    # time-blocked cross-validation: train on some stretches of driving, test on others
    blocks = np.array_split(np.arange(len(Z)), folds)
    report = {}
    for j, ctl in enumerate(CONTROLS):
        pred = np.zeros(len(Z))
        for b in blocks:
            tr = np.setdiff1d(np.arange(len(Z)), b)
            w, c = solve(Z[tr], Y[tr, j])
            pred[b] = Z[b] @ w + c
        y = Y[:, j]
        # a control that never varies in the recordings (e.g. pedals in calibrate-rays) has nothing to explain
        r2 = 1 - ((y - pred) ** 2).sum() / (((y - y.mean()) ** 2).sum() + 1e-9) if y.std() > 0 else 0.0
        corr = float(np.corrcoef(y, pred)[0, 1]) if y.std() > 0 else 0.0
        report[ctl] = {"cv_r2": round(float(r2), 3), "cv_corr": round(corr, 3)}

    readout = {"features": [n for n, k in zip(names, keep) if k], "mean": mu[keep].tolist(), "std": sd[keep].tolist(),
               "controls": {}, "report": report, "samples": int(len(X)), "ridge": ridge}
    for j, ctl in enumerate(CONTROLS):
        w, c = solve(Z, Y[:, j])
        top = np.argsort(-np.abs(w))[:8]
        readout["controls"][ctl] = {"weights": w.tolist(), "bias": float(c)}
        report[ctl]["top_neurons"] = [readout["features"][i] for i in top]
    Path(out).write_text(json.dumps(readout), encoding="utf-8")
    print(f"fitted on {len(X)} samples, {int(keep.sum())} active descending-neuron groups")
    for ctl, r in report.items():
        print(f"  {ctl:9s} held-out R^2={r['cv_r2']:+.3f}  corr={r['cv_corr']:+.3f}  top: {', '.join(r['top_neurons'][:5])}")
    print(f"saved -> {out}")
    return readout


class DriveReadout:
    """Applies a fitted read-out to live descending-neuron rates."""

    def __init__(self, path: str | Path, feats: DNFeatures):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        pos = {n: i for i, n in enumerate(feats.names)}
        missing = [n for n in d["features"] if n not in pos]
        if missing:
            raise ValueError(f"read-out uses neuron groups this brain does not have: {missing[:5]}")
        self.sel = np.array([pos[n] for n in d["features"]], dtype=np.int64)
        self.mu = np.asarray(d["mean"], np.float32)
        self.sd = np.asarray(d["std"], np.float32)
        self.W = np.stack([np.asarray(d["controls"][c]["weights"], np.float32) for c in CONTROLS])
        self.b = np.array([d["controls"][c]["bias"] for c in CONTROLS], np.float32)
        self.report = d.get("report", {})

    def __call__(self, rates: np.ndarray) -> dict[str, float]:
        z = (rates[self.sel] - self.mu) / self.sd
        y = self.W @ z + self.b
        return dict(zip(CONTROLS, (float(v) for v in y)))
