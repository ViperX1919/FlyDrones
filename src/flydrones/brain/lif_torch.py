"""CUDA (PyTorch) backend for :class:`~flydrones.brain.lif.LIFNetwork`.

Same neuron model, parameters and update order as the numpy simulator, so the
two are interchangeable (``brain.backend: torch``).

Speed trick (exact, not an approximation): a spike emitted at step t only
reaches its targets at step t + delay_steps (1.8 ms / 0.5 ms = 4 steps). So
spikes from up to ``delay_steps`` consecutive steps cannot influence each other
and can be delivered together with ONE sparse matrix x (n, k) product, which
costs about the same memory traffic as a single mat-vec. The per-step neuron
update is pure elementwise GPU work with no host synchronisation; spike counts
and the recorded raster are copied back once at the end of ``run``.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy import sparse

from .lif import LIFParams, StepStats


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


class TorchLIFNetwork:
    """GPU LIF network with the public interface of ``LIFNetwork``."""

    def __init__(self, weights: sparse.spmatrix, params: LIFParams | None = None, seed: int | None = 0,
                 device: str | None = None):
        self.p = params or LIFParams()
        self.device = torch.device(device or default_device())
        W = sparse.csr_matrix(weights, dtype=np.float32)
        if W.shape[0] != W.shape[1]:
            raise ValueError(f"connectivity must be square, got {W.shape}")
        W.sum_duplicates()
        W.eliminate_zeros()
        self.W = W
        self.n = W.shape[0]
        # (post, pre) CSR, pre-scaled to mV: arrivals = W @ spikes
        self._Wt = torch.sparse_csr_tensor(
            torch.as_tensor(W.indptr.astype(np.int32)),
            torch.as_tensor(W.indices.astype(np.int32)),
            torch.as_tensor((W.data * self.p.w_syn).astype(np.float32)),
            size=W.shape,
        ).to(self.device)
        self._nnz = int(W.nnz)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed or 0))

        self.delay_steps = max(1, int(round(self.p.delay / self.p.dt)))
        self.ref_steps = max(1, int(round(self.p.t_ref / self.p.dt)))
        self._decay_g = float(np.exp(-self.p.dt / self.p.tau_syn))
        self._k_v = float(self.p.dt / self.p.tau_m)
        self.bias = torch.zeros(self.n, dtype=torch.float32, device=self.device)
        self.reset()

        self._input_idx = torch.zeros(0, dtype=torch.int64, device=self.device)
        self._input_p = torch.zeros(0, dtype=torch.float32, device=self.device)
        self.stats = StepStats()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        dev, n = self.device, self.n
        self.v = torch.full((n,), self.p.v_rest, dtype=torch.float32, device=dev)
        self.g = torch.zeros(n, dtype=torch.float32, device=dev)
        self._buf = torch.zeros((self.delay_steps, n), dtype=torch.float32, device=dev)
        self._ref_left = torch.zeros(n, dtype=torch.int32, device=dev)
        # spikes waiting to be delivered: column k = spikes of step _pend_t0 + k
        self._pend = torch.zeros((n, self.delay_steps), dtype=torch.float32, device=dev)
        self._pend_slots: list[int] = []
        self._t = 0
        self.t_ms = 0.0

    def copy(self, seed: int | None = None) -> TorchLIFNetwork:
        clone = TorchLIFNetwork.__new__(TorchLIFNetwork)
        clone.__dict__.update(self.__dict__)
        clone.gen = torch.Generator(device=self.device)
        clone.gen.manual_seed(int(seed or 0))
        clone.bias = self.bias.clone()
        clone.reset()
        clone._input_idx = self._input_idx.clone()
        clone._input_p = self._input_p.clone()
        clone.stats = StepStats()
        return clone

    # ------------------------------------------------------------------ input
    def set_input(self, idx: np.ndarray, rates_hz: np.ndarray | float) -> None:
        idx = np.asarray(idx, dtype=np.int64)
        rates = np.broadcast_to(np.asarray(rates_hz, dtype=np.float32), idx.shape)
        keep = rates > 0
        self._input_idx = torch.as_tensor(idx[keep], device=self.device)
        # spike probability per step
        self._input_p = torch.as_tensor(np.ascontiguousarray(rates[keep]) * np.float32(self.p.dt / 1000.0), device=self.device)

    def set_bias(self, idx: np.ndarray, mv: np.ndarray | float) -> None:
        idx_t = torch.as_tensor(np.asarray(idx, dtype=np.int64), device=self.device)
        self.bias[idx_t] = torch.as_tensor(np.asarray(mv, dtype=np.float32), device=self.device)

    def inject(self, idx: np.ndarray, mv: float) -> None:
        self.g[torch.as_tensor(np.asarray(idx, dtype=np.int64), device=self.device)] += float(mv)

    # ------------------------------------------------------------------ core
    def _flush(self) -> None:
        """Deliver all pending spikes into the delay buffer with one sparse product."""
        k = len(self._pend_slots)
        if not k:
            return
        arrivals = (self._Wt @ self._pend[:, :k]).T  # (k, n)
        slots = torch.as_tensor(self._pend_slots, device=self.device)
        self._buf.index_add_(0, slots, arrivals)
        self._pend[:, :k].zero_()
        self._pend_slots.clear()

    def _update(self) -> torch.Tensor:
        """Neuron update for one dt; returns a float spike mask (no host sync)."""
        p = self.p
        slot = self._t % self.delay_steps
        arriving = self._buf[slot]
        self.g += arriving
        arriving.zero_()

        if self._input_idx.numel():
            hit = torch.rand(self._input_idx.numel(), generator=self.gen, device=self.device) < self._input_p
            self.g.index_add_(0, self._input_idx, hit.to(torch.float32) * float(p.w_syn * p.poisson_factor))

        ref = self._ref_left > 0
        g_frozen = self.g.clone()
        self.v += self._k_v * (p.v_rest - self.v + self.g + self.bias)
        if p.noise_mv > 0:
            self.v += torch.randn(self.n, generator=self.gen, device=self.device) * float(p.noise_mv * np.sqrt(p.dt))
        self.g *= self._decay_g
        # refractory neurons stay clamped (conductance frozen, not decayed)
        self.v.masked_fill_(ref, p.v_reset)
        self.g = torch.where(ref, g_frozen, self.g)
        self._ref_left.sub_(1).clamp_(min=0)

        spk = self.v > p.v_th
        self.v.masked_fill_(spk, p.v_reset)
        self.g.masked_fill_(spk, 0.0)
        self._ref_left.masked_fill_(spk, self.ref_steps)

        col = len(self._pend_slots)
        self._pend[:, col] = spk
        self._pend_slots.append(slot)
        self._t += 1
        self.t_ms += p.dt
        self.stats.steps += 1
        # the earliest pending spikes arrive delay_steps after they fired: deliver in time
        if len(self._pend_slots) == self.delay_steps:
            self._flush()
        return spk

    def step(self) -> np.ndarray:
        """Advance one dt. Returns indices of neurons that spiked (host sync; prefer ``run``)."""
        spk = self._update()
        self._flush()
        idx = torch.nonzero(spk).squeeze(1).cpu().numpy()
        self.stats.spikes += int(idx.size)
        return idx

    @torch.no_grad()
    def run(self, ms: float, record: np.ndarray | None = None) -> tuple[np.ndarray, list[tuple[float, np.ndarray]]]:
        steps = max(1, int(round(ms / self.p.dt)))
        counts = torch.zeros(self.n, dtype=torch.int32, device=self.device)
        rec = None
        if record is not None and len(record):
            rec = torch.as_tensor(np.asarray(record, dtype=np.int64), device=self.device)
            rec_hist = torch.zeros((steps, rec.numel()), dtype=torch.bool, device=self.device)
        t_start = self.t_ms
        for i in range(steps):
            spk = self._update()
            counts += spk
            if rec is not None:
                rec_hist[i] = spk[rec]
        self._flush()

        counts_np = counts.cpu().numpy()
        n_spk = int(counts_np.sum())
        self.stats.spikes += n_spk
        raster: list[tuple[float, np.ndarray]] = []
        if rec is not None:
            hist = rec_hist.cpu().numpy()
            for i in np.flatnonzero(hist.any(axis=1)):
                raster.append((t_start + (i + 1) * self.p.dt, np.flatnonzero(hist[i])))
        return counts_np, raster
