"""A live picture of the brain for the BeamNG "Fly Brain" HUD app.

Two halves:

* :func:`export_layout` (run once, ``flydrones export-brain-view``) picks a few thousand neurons of
  the model, looks up where their cell bodies really are (``somaLocation`` in the MaleCNS
  annotations) and writes their 2D positions, regions and a few labelled landmarks to a JSON file
  the HUD app draws.
* :class:`BrainView` (used by the car pilot every tick) reports which of those neurons just fired,
  packed as one bit each, so a tick costs about a kilobyte to send.

The view: the brain seen from behind (the fly's left is on the left, as for a driver sitting in the
car), with the ventral nerve cord, which really runs back from the brain into the body, drawn
hanging below it. Positions are real; the firing is the simulation's.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

# region index -> name; the HUD app colours by index
REGIONS = ("optic lobe", "visual projection", "central brain", "descending", "nerve cord", "motor")


def _region(superclass: str) -> int:
    if superclass.startswith("descending"):
        return 3
    if superclass == "vnc_motor" or superclass == "cb_motor":
        return 5
    if superclass.startswith("vnc") or "ascending" in superclass:
        return 4
    if superclass.startswith("visual"):
        return 1
    if superclass.startswith("ol"):
        return 0
    return 2


def export_layout(brain_npz: str | Path, annotations: str | Path, out: str | Path, n: int = 8192, seed: int = 0) -> Path:
    import pyarrow.feather as feather

    d = np.load(brain_npz, allow_pickle=True)
    body_ids = d["body_ids"]
    superclass, types, sides = d["superclass"].astype(str), d["types"].astype(str), d["sides"].astype(str)
    table = feather.read_table(annotations, columns=["bodyId", "somaLocation"]).to_pandas()
    where = dict(zip(table["bodyId"].to_numpy(), table["somaLocation"]))
    xyz = np.full((len(body_ids), 3), np.nan)
    for i, b in enumerate(body_ids):
        p = where.get(int(b))
        if p is not None and len(p) == 3:
            xyz[i] = p
    have = ~np.isnan(xyz[:, 0])
    region = np.array([_region(s) for s in superclass])

    # Who gets drawn. Everything that matters to the driving is kept whole: every descending neuron
    # (the brain's output), the looming detectors, the motor neurons. The rest is sampled.
    rng = np.random.default_rng(seed)
    is_type = lambda *names: np.isin(types, names)  # noqa: E731
    motion = is_type("T4a", "T5a", "T4b", "T5b", "T4c", "T5c", "T4d", "T5d")
    keep = have & (np.char.startswith(superclass, "descending") | is_type("LPLC2", "LC4") | (region == 5))
    chosen = set(np.flatnonzero(keep).tolist())

    def take(mask: np.ndarray, count: int) -> None:
        pool = np.setdiff1d(np.flatnonzero(mask & have), np.fromiter(chosen, int, len(chosen)))
        chosen.update(rng.choice(pool, min(count, pool.size), replace=False).tolist())

    left = n - len(chosen)
    take(motion, int(left * 0.24))                      # the motion detectors the ray eyes drive
    take((region == 0) & ~motion, int(left * 0.26))
    take(region == 1, int(left * 0.10))
    take(region == 2, int(left * 0.24))
    take(region == 4, n - len(chosen))
    idx = np.array(sorted(chosen))[:n]

    # Brain: seen from behind, x mirrored so the fly's left is on the left; up is up (-y is up in the
    # data). Cord: its long axis (z, running back into the body) drawn downward below the brain.
    p = xyz[idx]
    cord = p[:, 2] > 55000
    x = 1.0 - (p[:, 0] - np.nanmin(xyz[:, 0])) / np.ptp(xyz[have, 0])
    brain_y = (p[:, 1] - 4000) / 52000                  # 0 = top of the brain, 1 = its underside
    cord_y = 1.02 + (p[:, 2] - 60000) / 75000 * 0.62    # hangs below, squashed to stay compact
    y = np.where(cord, cord_y, brain_y)
    x = np.where(cord, 0.5 + (x - 0.5) * 0.9, x)
    y = y / 1.66                                        # whole figure into 0..1

    def mark(mask: np.ndarray, side: str | None = None) -> list[int] | None:
        sel = np.isin(idx, np.flatnonzero(mask & ((sides == side) if side else True)))
        return [int(x[sel].mean() * 1000), int(y[sel].mean() * 1000)] if sel.any() else None

    marks = {
        "motion_L": mark(motion, "L"), "motion_R": mark(motion, "R"),
        "loom_L": mark(is_type("LPLC2"), "L"), "loom_R": mark(is_type("LPLC2"), "R"),
        "escape_L": mark(is_type("DNp01"), "L"), "escape_R": mark(is_type("DNp01"), "R"),
        "descending": mark(region == 3), "motor": mark((region == 5) & (xyz[:, 2] > 55000)),
    }
    # groups the app counts spikes in, as [start, end) runs would not be contiguous: send index lists
    groups = {
        "motion_L": np.flatnonzero(np.isin(idx, np.flatnonzero(motion & (sides == "L")))),
        "motion_R": np.flatnonzero(np.isin(idx, np.flatnonzero(motion & (sides == "R")))),
        "loom": np.flatnonzero(np.isin(idx, np.flatnonzero(is_type("LPLC2", "LC4")))),
        "escape": np.flatnonzero(np.isin(idx, np.flatnonzero(is_type("DNp01")))),
        "descending": np.flatnonzero(region[idx] == 3),
        "cord": np.flatnonzero((region[idx] == 4) | (region[idx] == 5)),
    }
    layout = {
        "n": int(idx.size), "regions": list(REGIONS),
        "x": np.round(x * 1000).astype(int).tolist(), "y": np.round(y * 1000).astype(int).tolist(),
        "r": region[idx].tolist(), "idx": idx.tolist(),
        "marks": {k: v for k, v in marks.items() if v}, "groups": {k: v.tolist() for k, v in groups.items()},
        "note": "MaleCNS v1.0 soma positions; brain seen from behind, nerve cord drawn below",
    }
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(layout, separators=(",", ":")), encoding="utf-8")
    counts = {REGIONS[k]: int((region[idx] == k).sum()) for k in range(len(REGIONS))}
    print(f"{idx.size} neurons -> {out} ({out.stat().st_size // 1024} KB): {counts}")
    return out


class BrainView:
    """Which of the drawn neurons fired this tick, as base64 of one bit per neuron."""

    def __init__(self, layout_path: str | Path, n_neurons: int):
        layout = json.loads(Path(layout_path).read_text(encoding="utf-8"))
        self.idx = np.asarray(layout["idx"], dtype=np.int64)
        if self.idx.size and self.idx.max() >= n_neurons:
            raise ValueError(f"{layout_path} was exported for a different brain; run `flydrones export-brain-view` again")

    def frame(self, counts: np.ndarray) -> str:
        return base64.b64encode(np.packbits(np.asarray(counts)[self.idx] > 0).tobytes()).decode("ascii")
