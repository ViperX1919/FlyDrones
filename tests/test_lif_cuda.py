import numpy as np
import pytest

from flydrones.brain import build_minifly
from flydrones.brain.lif import LIFNetwork, LIFParams

torch = pytest.importorskip("torch")
lif_cuda = pytest.importorskip("flydrones.brain.lif_cuda")
pytestmark = pytest.mark.skipif(not lif_cuda.cuda_kernels_available(), reason="needs an NVIDIA GPU and cupy-cuda12x[ctk]")


def test_cuda_matches_numpy_spike_for_spike():
    """Without Poisson noise both simulators are deterministic and must agree exactly."""
    c = build_minifly()
    drive = np.arange(0, c.n, 7)
    out = []
    for cls in (LIFNetwork, lif_cuda.CudaLIFNetwork):
        net = cls(c.weights, LIFParams(noise_mv=0), seed=0)
        net.set_bias(drive, 12.0)
        counts, _ = net.run(500)
        out.append(counts)
    assert out[0].sum() > 100
    np.testing.assert_array_equal(out[0], out[1])


def test_cuda_poisson_rate_and_raster():
    c = build_minifly()
    net = lif_cuda.CudaLIFNetwork(c.weights, LIFParams(noise_mv=0), seed=3)
    idx = np.arange(20)
    net.set_input(idx, 100.0)
    counts, raster = net.run(1000, record=idx)
    assert 40 < counts[idx].mean() < 160
    assert sum(len(p) for _, p in raster) == counts[idx].sum()
