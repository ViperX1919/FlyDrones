"""Hand-written CUDA kernels (via CuPy NVRTC) for the LIF network.

Two kernels per 0.5 ms step:

* ``lif_update``  one thread per neuron: delayed synaptic input, Poisson drive,
  membrane update, refractoriness and spike detection, fused.
* ``propagate``   one warp per neuron that spiked, walking its CSC column
  (outgoing synapses) and atomically adding into the delay buffer.

Work in ``propagate`` scales with the number of synaptic events (~0.1M per step
for the full MaleCNS), not with the 10M connections, which is what makes the
166k-neuron brain run faster than real time. Same model and update order as
:class:`~flydrones.brain.lif.LIFNetwork`; state is held in torch tensors so the
rest of FlyDrones (and ``TorchLIFNetwork``) can read it.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

from .lif import LIFParams, StepStats
from .lif_torch import TorchLIFNetwork

# keep CuPy's kernel cache next to the project, not in the user profile on C:
os.environ.setdefault("CUPY_CACHE_DIR", str(Path(__file__).resolve().parents[4] / ".cache" / "cupy"))

_SRC = r"""
__device__ __forceinline__ unsigned int mix(unsigned int x) {
    x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x;
}
__device__ __forceinline__ float u01(unsigned int h) { return (h >> 8) * (1.0f / 16777216.0f); }

extern "C" __global__ void lif_update(
    const int n, float* __restrict__ v, float* __restrict__ g, float* __restrict__ buf_slot,
    int* __restrict__ ref_left, const float* __restrict__ bias, const float* __restrict__ p_in,
    const float kick, const unsigned int seed, const unsigned int t,
    const float v_rest, const float v_reset, const float v_th, const float k_v, const float decay_g,
    const int ref_steps, const float noise_std,
    unsigned char* __restrict__ spk, int* __restrict__ counts,
    const int* __restrict__ rec_pos, unsigned char* __restrict__ rec_row)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i] + buf_slot[i];
    buf_slot[i] = 0.0f;
    const unsigned int h = mix((unsigned int)i ^ mix(t * 0x9E3779B9U + seed));
    const float p = p_in[i];
    if (p > 0.0f && u01(h) < p) gi += kick;

    int r = ref_left[i];
    float vi = v[i];
    vi += k_v * (v_rest - vi + gi + bias[i]);
    if (noise_std > 0.0f) {  // Box-Muller from two hashed uniforms
        const float a = fmaxf(u01(mix(h ^ 0x68bc21ebU)), 1e-7f), b = u01(mix(h ^ 0x02e5be93U));
        vi += noise_std * sqrtf(-2.0f * logf(a)) * cospif(2.0f * b);
    }
    float gd = gi * decay_g;
    if (r > 0) { vi = v_reset; gd = gi; r -= 1; }  // refractory: clamped, conductance frozen

    unsigned char s = 0;
    if (vi > v_th) { vi = v_reset; gd = 0.0f; r = ref_steps; s = 1; counts[i] += 1; }
    v[i] = vi; g[i] = gd; ref_left[i] = r; spk[i] = s;
    if (rec_row) { const int q = rec_pos[i]; if (q >= 0) rec_row[q] = s; }  // raster, no extra launch
}

extern "C" __global__ void propagate(
    const int n, const unsigned char* __restrict__ spk, const long long* __restrict__ indptr,
    const int* __restrict__ indices, const float* __restrict__ data, float* __restrict__ buf_slot)
{
    const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const int pre = (int)(tid >> 5);
    const int lane = threadIdx.x & 31;
    if (pre >= n || !spk[pre]) return;
    const long long e = indptr[pre + 1];
    for (long long k = indptr[pre] + lane; k < e; k += 32) atomicAdd(&buf_slot[indices[k]], data[k]);
}
"""

_module = None


def _kernels():
    global _module
    if _module is None:
        import cupy as cp

        _module = cp.RawModule(code=_SRC, options=("--use_fast_math",))
    return _module.get_function("lif_update"), _module.get_function("propagate")


def cuda_kernels_available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        _kernels()
        return True
    except Exception:  # noqa: BLE001 - no CuPy / no NVRTC: fall back to plain torch
        return False


class CudaLIFNetwork(TorchLIFNetwork):
    """Fastest backend: two custom kernels per step, no host sync inside ``run``."""

    BLOCK = 256

    def __init__(self, weights: sparse.spmatrix, params: LIFParams | None = None, seed: int | None = 0,
                 device: str | None = "cuda"):
        import cupy as cp

        self._cp = cp
        self.p = params or LIFParams()
        self.device = torch.device(device or "cuda")
        W = sparse.csc_matrix(weights, dtype=np.float32)
        if W.shape[0] != W.shape[1]:
            raise ValueError(f"connectivity must be square, got {W.shape}")
        W.sum_duplicates()
        W.eliminate_zeros()
        self.W = W
        self.n = W.shape[0]
        dev = self.device
        self._indptr = torch.as_tensor(W.indptr.astype(np.int64), device=dev)
        self._indices = torch.as_tensor(W.indices.astype(np.int32), device=dev)
        self._data = torch.as_tensor((W.data * self.p.w_syn).astype(np.float32), device=dev)
        self._seed = int(seed or 0) & 0xFFFFFFFF
        self._k_update, self._k_prop = _kernels()

        self.delay_steps = max(1, int(round(self.p.delay / self.p.dt)))
        self.ref_steps = max(1, int(round(self.p.t_ref / self.p.dt)))
        self._decay_g = float(np.exp(-self.p.dt / self.p.tau_syn))
        self._k_v = float(self.p.dt / self.p.tau_m)
        self.bias = torch.zeros(self.n, dtype=torch.float32, device=dev)
        self._p_in = torch.zeros(self.n, dtype=torch.float32, device=dev)
        self.reset()
        self.stats = StepStats()

    def reset(self) -> None:
        dev, n = self.device, self.n
        self.v = torch.full((n,), self.p.v_rest, dtype=torch.float32, device=dev)
        self.g = torch.zeros(n, dtype=torch.float32, device=dev)
        self._buf = torch.zeros((self.delay_steps, n), dtype=torch.float32, device=dev)
        self._ref_left = torch.zeros(n, dtype=torch.int32, device=dev)
        self._spk = torch.zeros(n, dtype=torch.uint8, device=dev)
        self._t = 0
        self.t_ms = 0.0

    def copy(self, seed: int | None = None) -> CudaLIFNetwork:
        clone = CudaLIFNetwork.__new__(CudaLIFNetwork)
        clone.__dict__.update(self.__dict__)
        clone._seed = int(seed or 0) & 0xFFFFFFFF
        clone.bias = self.bias.clone()
        clone._p_in = self._p_in.clone()
        clone.reset()
        clone.stats = StepStats()
        return clone

    def set_input(self, idx: np.ndarray, rates_hz: np.ndarray | float) -> None:
        idx = np.asarray(idx, dtype=np.int64)
        rates = np.broadcast_to(np.asarray(rates_hz, dtype=np.float32), idx.shape)
        p = np.zeros(self.n, dtype=np.float32)
        np.add.at(p, idx, rates * np.float32(self.p.dt / 1000.0))  # spike probability per step
        self._p_in = torch.as_tensor(p, device=self.device)

    # ------------------------------------------------------------------ core
    def _launch(self, counts: torch.Tensor, rec_pos: torch.Tensor | None = None, rec_row: int = 0) -> None:
        p, n, B = self.p, self.n, self.BLOCK
        slot = self._buf[self._t % self.delay_steps]
        ptr = lambda t: t.data_ptr()  # noqa: E731
        f32, i32, u32 = np.float32, np.int32, np.uint32
        self._k_update(
            ((n + B - 1) // B,), (B,),
            (i32(n), ptr(self.v), ptr(self.g), ptr(slot), ptr(self._ref_left), ptr(self.bias), ptr(self._p_in),
             f32(p.w_syn * p.poisson_factor), u32(self._seed), u32(self._t & 0xFFFFFFFF),
             f32(p.v_rest), f32(p.v_reset), f32(p.v_th), f32(self._k_v), f32(self._decay_g),
             i32(self.ref_steps), f32(p.noise_mv * np.sqrt(p.dt)), ptr(self._spk), ptr(counts),
             ptr(rec_pos) if rec_pos is not None else np.uintp(0), np.uintp(rec_row)),
        )
        # spikes of this step land in the same slot, which is read again delay_steps later
        self._k_prop(
            ((n * 32 + B - 1) // B,), (B,),
            (i32(n), ptr(self._spk), ptr(self._indptr), ptr(self._indices), ptr(self._data), ptr(slot)),
        )
        self._t += 1
        self.t_ms += p.dt
        self.stats.steps += 1

    def step(self) -> np.ndarray:
        counts = torch.zeros(self.n, dtype=torch.int32, device=self.device)
        self._launch(counts)
        idx = torch.nonzero(self._spk).squeeze(1).cpu().numpy()
        self.stats.spikes += int(idx.size)
        return idx

    @torch.no_grad()
    def run(self, ms: float, record: np.ndarray | None = None) -> tuple[np.ndarray, list[tuple[float, np.ndarray]]]:
        steps = max(1, int(round(ms / self.p.dt)))
        counts = torch.zeros(self.n, dtype=torch.int32, device=self.device)
        rec = None
        if record is not None and len(record):
            rec = np.asarray(record, dtype=np.int64)
            rec_pos = torch.full((self.n,), -1, dtype=torch.int32, device=self.device)
            rec_pos[torch.as_tensor(rec, device=self.device)] = torch.arange(rec.size, dtype=torch.int32, device=self.device)
            rec_hist = torch.zeros((steps, rec.size), dtype=torch.uint8, device=self.device)
        t_start = self.t_ms
        # torch and CuPy both issue to the legacy default stream, so ordering is preserved
        if rec is None:
            for _ in range(steps):
                self._launch(counts)
        else:
            base, row = rec_hist.data_ptr(), rec.size  # raw row pointers: no per-step tensor views
            for i in range(steps):
                self._launch(counts, rec_pos, base + i * row)

        counts_np = counts.cpu().numpy()
        self.stats.spikes += int(counts_np.sum())
        raster: list[tuple[float, np.ndarray]] = []
        if rec is not None:
            hist = rec_hist.cpu().numpy()
            for i in np.flatnonzero(hist.any(axis=1)):
                raster.append((t_start + (i + 1) * self.p.dt, np.flatnonzero(hist[i])))
        return counts_np, raster
