import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from simulator import simulate_epilogue

def test_dram_strict_ordering():
    d1, d2, a1, a2 = simulate_epilogue()
    assert a2.dram_bytes_mb < a1.dram_bytes_mb < d2.dram_bytes_mb < d1.dram_bytes_mb

def test_single_kernel_launch():
    _, _, a1, a2 = simulate_epilogue()
    assert a1.num_kernels == 1
    assert a2.num_kernels == 1

def test_dram_savings_over_65pct():
    _, _, a1, a2 = simulate_epilogue()
    assert a1.dram_reduction_pct >= 65.0
    assert a2.dram_reduction_pct >= 70.0

def test_latency_reduction():
    d1, d2, a1, a2 = simulate_epilogue()
    assert a2.total_time_us < a1.total_time_us < d2.total_time_us < d1.total_time_us

def test_scales_with_tensor_size():
    small = simulate_epilogue(n_elems=1024 * 1024)
    large = simulate_epilogue(n_elems=8 * 1024 * 1024)
    assert large[2].dram_bytes_mb == 8.0 * small[2].dram_bytes_mb

def test_determinism():
    assert simulate_epilogue() == simulate_epilogue()
