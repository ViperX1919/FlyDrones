"""Camera frames -> fly-eye features.

The frame is split into a left and a right "eye". Each eye is a grid of
ommatidia-like cells. For every cell we compute:

* ``brightness``  mean luminance (drives R1-R6 photoreceptors)
* ``ftb`` / ``btf``  front-to-back / back-to-front motion (T4a/T5a, T4b/T5b)
* ``up`` / ``down``  scene moving up / down (T4c/T5c, T4d/T5d)
* ``loom``        the flow field expands on both axes - something is approaching (LPLC2)
* ``loom_speed``  how fast looming grows (LC4)

Motion is estimated with a tiny per-cell Lucas-Kanade solve in pure numpy, so
no OpenCV is required. All features are normalised to 0..1.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FEATURES = ("brightness", "ftb", "btf", "up", "down", "loom", "loom_speed")


@dataclass
class EyeFeatures:
    grids: dict[str, np.ndarray] = field(default_factory=dict)  # feature -> (rows, cols)

    def get(self, name: str) -> np.ndarray:
        return self.grids[name]


@dataclass
class VisualFrame:
    eyes: dict[str, EyeFeatures]
    expansion: float = 0.0
    rotation: float = 0.0  # + = scene moves right (drone yawing left)
    vertical: float = 0.0  # + = scene moves up (drone sinking)

    def scalars(self) -> dict[str, float]:
        return {"expansion": self.expansion, "rotation": self.rotation, "vertical": self.vertical}


def to_gray(frame: np.ndarray) -> np.ndarray:
    f = np.asarray(frame)
    if f.ndim == 3:
        f = f[..., :3].astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    return f.astype(np.float32) / (255.0 if f.max() > 1.5 else 1.0)


def resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    """Area-average resize without OpenCV."""
    H, W = img.shape
    ys = (np.arange(h + 1) * H / h).astype(int)
    xs = (np.arange(w + 1) * W / w).astype(int)
    c = np.cumsum(np.cumsum(np.pad(img, ((1, 0), (1, 0))), axis=0), axis=1)
    y0, y1 = ys[:-1], np.maximum(ys[1:], ys[:-1] + 1)
    x0, x1 = xs[:-1], np.maximum(xs[1:], xs[:-1] + 1)
    s = c[np.ix_(y1, x1)] - c[np.ix_(y0, x1)] - c[np.ix_(y1, x0)] + c[np.ix_(y0, x0)]
    area = (y1 - y0)[:, None] * (x1 - x0)[None, :]
    return (s / area).astype(np.float32)


def box_blur(img: np.ndarray, r: int) -> np.ndarray:
    if r <= 0:
        return img
    k = 2 * r + 1
    p = np.pad(img, r, mode="edge")
    c = np.cumsum(np.cumsum(np.pad(p, ((1, 0), (1, 0))), axis=0), axis=1)
    return ((c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)).astype(np.float32)


class Retina:
    def __init__(self, width: int = 96, height: int = 72, grid: tuple[int, int] = (6, 8), flow_gain: float = 1.2,
                 loom_gain: float = 5.0, blur: int = 1, loom_floor: float = 0.05, loom_adapt: float = 0.0,
                 light_adapt: bool = False, loom_mode: str = "flow", loom_horizon: float = 0.58,
                 loom_tau_on: float = 0.5, loom_tau_full: float = 1.5, loom_smooth: float = 1.0):
        self.w, self.h = int(width) // 2 * 2, int(height)
        self.rows, self.cols = int(grid[0]), int(grid[1])
        self.flow_gain = float(flow_gain)
        self.loom_gain = float(loom_gain)
        self.loom_floor = float(loom_floor)
        self.blur = int(blur)
        # 0 = off. Otherwise the per-frame rate of a slow baseline that is subtracted from the
        # expansion signal, so steady flow from one's own forward motion stops counting as
        # looming and only expansion ABOVE the recent level does (sensory adaptation).
        self.loom_adapt = float(loom_adapt)
        self._loom_base: float | None = None
        # photoreceptor light adaptation: normalise each frame's mean and contrast
        self.light_adapt = bool(light_adapt)
        # "flow": looming = expansion of the texture flow field (original).
        # "scale": LPLC2-like - how fast the left / centre / right thirds of the view ABOVE the
        # horizon are zooming (1 / time-to-contact). Works on untextured walls because it only
        # needs their silhouette edges, and ignores the ground, which always expands.
        self.loom_mode = str(loom_mode)
        self.loom_horizon = float(loom_horizon)
        self.loom_tau_on = float(loom_tau_on)  # 1/s where looming starts (time-to-contact 2 s)
        self.loom_tau_full = float(loom_tau_full)  # 1/s where looming saturates (0.67 s)
        self._scale_grids = None
        # temporal integration of 1/tau (EMA factor per frame, 1 = none): a real approach keeps
        # growing over several frames, single-frame matching noise does not
        self.loom_smooth = float(loom_smooth)
        self._inv_tau_s: dict[str, float] | None = None
        self.last_inv_tau = {"L": 0.0, "C": 0.0, "R": 0.0}
        self.prev: np.ndarray | None = None
        self.prev_exp = {"L": 0.0, "R": 0.0}
        self._loom_ema: float | None = None

    @classmethod
    def from_config(cls, cfg: dict) -> Retina:
        v = cfg.get("vision", {})
        return cls(v.get("width", 96), v.get("height", 72), tuple(v.get("grid", (6, 8))), v.get("flow_gain", 1.2),
                   v.get("loom_gain", 5.0), v.get("blur", 1), v.get("loom_floor", 0.05), v.get("loom_adapt", 0.0),
                   v.get("light_adapt", False), v.get("loom_mode", "flow"), v.get("loom_horizon", 0.58),
                   v.get("loom_tau_on", 0.5), v.get("loom_tau_full", 1.5), v.get("loom_smooth", 1.0))

    def reset(self) -> None:
        self.prev = None
        self._loom_ema = None
        self._loom_base = None
        self._inv_tau_s = None

    def _scale_looming(self, img: np.ndarray, prev: np.ndarray, dt: float) -> dict[str, float]:
        """1/time-to-contact per sector (L, C, R) from the best zoom between frames."""
        h, w = img.shape
        hy = int(self.loom_horizon * h)
        if self._scale_grids is None or self._scale_grids[0] != img.shape:
            scales = np.linspace(0.99, 1.20, 15).astype(np.float32)
            ys, xs = np.mgrid[0:hy, 0:w].astype(np.float32)
            cx, cy = (w - 1) / 2, float(hy)  # focus of expansion: centre of the horizon
            grids = []
            for sc in scales:  # where each current pixel was in the previous frame
                sy, sx = cy + (ys - cy) / sc, cx + (xs - cx) / sc
                y0, x0 = np.floor(sy).astype(int).clip(0, h - 2), np.floor(sx).astype(int).clip(0, w - 2)
                grids.append((y0, x0, (sy - y0).clip(0, 1), (sx - x0).clip(0, 1)))
            self._scale_grids = (img.shape, scales, grids)
        _, scales, grids = self._scale_grids
        cur = img[:hy]
        gy, gx = np.gradient(cur)
        wgt = np.sqrt(gx * gx + gy * gy)  # edges carry the information
        thirds = np.array_split(np.arange(w), 3)
        errs = np.zeros((len(scales), 3), np.float32)
        for k, (y0, x0, fy, fx) in enumerate(grids):
            warped = ((prev[y0, x0] * (1 - fx) + prev[y0, x0 + 1] * fx) * (1 - fy)
                      + (prev[y0 + 1, x0] * (1 - fx) + prev[y0 + 1, x0 + 1] * fx) * fy)
            e = np.abs(cur - warped) * wgt
            errs[k] = [e[:, t].sum() / (wgt[:, t].sum() + 1e-6) for t in thirds]
        out = {}
        for j, name in enumerate("LCR"):
            k = int(np.argmin(errs[:, j]))
            if 0 < k < len(scales) - 1:  # parabolic refinement between neighbouring scales
                a, b, c = errs[k - 1, j], errs[k, j], errs[k + 1, j]
                off = 0.5 * (a - c) / (a - 2 * b + c + 1e-9)
                sc = scales[k] + float(np.clip(off, -0.5, 0.5)) * (scales[1] - scales[0])
            else:
                sc = scales[k]
            clarity = (errs[:, j].max() - errs[k, j]) / (errs[:, j].max() + 1e-6)  # how clear the match is
            out[name] = float(max(0.0, sc - 1.0) / max(dt, 1e-3)) * float(np.clip(clarity * 4, 0, 1))
        return out

    def encode(self, frame: np.ndarray | None, ego_expansion: float = 0.0, dt: float = 0.05) -> VisualFrame:
        """``ego_expansion``: expansion expected from one's own forward motion (a corollary
        discharge, e.g. from vehicle speed). It is subtracted before the looming channels."""
        if frame is None:
            zero = np.zeros((self.rows, self.cols), np.float32)
            return VisualFrame({e: EyeFeatures({f: zero for f in FEATURES}) for e in "LR"})
        img = resize(to_gray(frame), self.w, self.h)
        if self.light_adapt:
            img = np.clip(0.5 + 0.2 * (img - img.mean()) / (img.std() + 0.02), 0.0, 1.0).astype(np.float32)
        img = box_blur(img, self.blur)
        prev = self.prev if self.prev is not None and self.prev.shape == img.shape else img
        self.prev = img

        Iy, Ix = np.gradient((img + prev) * 0.5)
        It = img - prev
        full_w = (self.w // 2) * 2
        ncols = self.cols * 2  # both eyes side by side

        rh, cw = self.h // self.rows, full_w // ncols

        def cells(a: np.ndarray) -> np.ndarray:
            a = a[: rh * self.rows, : cw * ncols]
            return a.reshape(self.rows, rh, ncols, cw).transpose(0, 2, 1, 3).reshape(self.rows, ncols, -1)

        ix, iy, it = cells(Ix), cells(Iy), cells(It)
        sxx = (ix * ix).sum(-1) + 1e-4
        syy = (iy * iy).sum(-1) + 1e-4
        sxy = (ix * iy).sum(-1)
        sxt = (ix * it).sum(-1)
        syt = (iy * it).sum(-1)
        det = sxx * syy - sxy**2
        vx = (-syy * sxt + sxy * syt) / det
        vy = (sxy * sxt - sxx * syt) / det
        energy = sxx + syy
        texture = np.clip(energy / (np.median(energy) + 1e-6), 0, 1)
        vx, vy = np.clip(vx, -3, 3) * texture, np.clip(vy, -3, 3) * texture
        # Looming = expansion of the flow field. Fit vx = a + ex*x and vy = b + ey*y
        # (texture-weighted least squares). Rotation only shifts (a), climbing only
        # stretches one axis, an approaching object stretches both: loom = min(ex, ey).
        exp_all = _expansion(vx, vy, texture)
        exp_l = _expansion(vx[:, : self.cols], vy[:, : self.cols], texture[:, : self.cols])
        exp_r = _expansion(vx[:, self.cols :], vy[:, self.cols :], texture[:, self.cols :])
        self._loom_ema = exp_all if self._loom_ema is None else 0.5 * self._loom_ema + 0.5 * exp_all
        loom_in = self._loom_ema - ego_expansion
        exp_l, exp_r = exp_l - ego_expansion, exp_r - ego_expansion
        if self.loom_adapt > 0:
            base = self._loom_base
            cur = max(0.0, loom_in)
            base = cur if base is None else base + self.loom_adapt * (cur - base)
            self._loom_base = base
            loom_in = loom_in - base
            exp_l, exp_r = exp_l - base, exp_r - base
        loom_level = float(np.clip((loom_in - self.loom_floor) * self.loom_gain, 0, 1))
        side_l = float(np.clip(0.5 + (exp_l - exp_r) * 2.0, 0.0, 1.0))
        loom_by_eye = {"L": loom_level * min(1.0, 2 * side_l), "R": loom_level * min(1.0, 2 * (1 - side_l))}
        if self.loom_mode == "scale":
            it = self._scale_looming(img, prev, dt) if prev is not img else {"L": 0.0, "C": 0.0, "R": 0.0}
            if self._inv_tau_s is None or self.loom_smooth >= 1.0:
                self._inv_tau_s = dict(it)
            else:
                a = self.loom_smooth
                self._inv_tau_s = {k: (1 - a) * self._inv_tau_s[k] + a * v for k, v in it.items()}
            it = self._inv_tau_s
            self.last_inv_tau = it
            span = self.loom_tau_full - self.loom_tau_on
            lv = {k: float(np.clip((v - self.loom_tau_on) / span, 0, 1)) for k, v in it.items()}
            loom_by_eye = {"L": max(lv["L"], 0.8 * lv["C"]), "R": max(lv["R"], 0.8 * lv["C"])}
        bright = cells(img).mean(-1)

        eyes: dict[str, EyeFeatures] = {}
        g = self.flow_gain
        for eye, sl in (("L", slice(0, self.cols)), ("R", slice(self.cols, ncols))):
            ex, ey = vx[:, sl], vy[:, sl]
            ftb_sign = -1.0 if eye == "L" else 1.0  # front-to-back = away from the midline
            grids = {
                "brightness": bright[:, sl],
                "ftb": np.clip(ftb_sign * ex / g, 0, 1),
                "btf": np.clip(-ftb_sign * ex / g, 0, 1),
                "up": np.clip(-ey / g, 0, 1),
                "down": np.clip(ey / g, 0, 1),
                "loom": np.full(ex.shape, loom_by_eye[eye], dtype=np.float32),
            }
            lv = loom_by_eye[eye]
            grids["loom_speed"] = np.full_like(grids["loom"], np.clip((lv - self.prev_exp[eye]) * 3, 0, 1))
            self.prev_exp[eye] = 0.7 * self.prev_exp[eye] + 0.3 * lv
            eyes[eye] = EyeFeatures({k: v.astype(np.float32) for k, v in grids.items()})
        exp_total = float(self._loom_ema)
        rot_total = float(vx.mean())
        vert_total = float(-vy.mean())
        return VisualFrame(eyes, expansion=exp_total, rotation=rot_total, vertical=vert_total)


def _expansion(vx: np.ndarray, vy: np.ndarray, w: np.ndarray) -> float:
    """min(horizontal stretch, vertical stretch) of a flow grid, in px/frame per cell."""
    rows, cols = vx.shape
    xx = np.arange(cols, dtype=np.float32) - (cols - 1) / 2
    yy = np.arange(rows, dtype=np.float32) - (rows - 1) / 2
    X = np.broadcast_to(xx[None, :], vx.shape)
    Y = np.broadcast_to(yy[:, None], vy.shape)

    def slope(v: np.ndarray, c: np.ndarray) -> float:
        sw = w.sum() + 1e-6
        cm = (w * c).sum() / sw
        vm = (w * v).sum() / sw
        var = (w * (c - cm) ** 2).sum()
        return float((w * (c - cm) * (v - vm)).sum() / (var + 1e-6))

    return min(slope(vx, X), slope(vy, Y))
