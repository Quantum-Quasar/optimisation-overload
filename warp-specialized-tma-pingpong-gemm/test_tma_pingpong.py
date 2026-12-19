"""Pytest suite (>=6 thorough tests) for `warp-specialized-tma-pingpong-gemm`."""

from pathlib import Path
import sys

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (
    EPI_AND_BARRIER_KB,
    STAGE_BYTES_KB,
    b200_spec,
    h100_spec,
    run_benchmark_matrix,
    simulate_kernel,
    standard_shapes,
)


def _shape(name: str):
    return {s.name: s for s in standard_shapes()}[name]


def test_deterministic_reproducibility():
    m1 = run_benchmark_matrix()
    m2 = run_benchmark_matrix()
    assert m1 == m2
    assert set(m1.keys()) == {"H100-SXM5", "B200-SXM"}
    assert len(m1["H100-SXM5"]) == 5


def test_smem_capacity_boundary_and_overflow():
    h100 = h100_spec()
    sh = _shape("8192x8192x8192")
    # S=6 -> 6*32 + 18 = 210 KB <= 228 KB (fits)
    r6 = simulate_kernel(h100, sh, "TMAPingPong-GEMM", s_buf=6)
    assert r6.smem_used_kb == 6 * STAGE_BYTES_KB + EPI_AND_BARRIER_KB == 210
    assert r6.smem_overflow is False
    # S=7 -> 7*32 + 18 = 242 KB > 228 KB (overflows)
    r7 = simulate_kernel(h100, sh, "TMAPingPong-GEMM", s_buf=7)
    assert r7.smem_used_kb == 242
    assert r7.smem_overflow is True
    # OverStaged-Spill (S=8) -> 274 KB > 228 KB
    r8 = simulate_kernel(h100, sh, "OverStaged-Spill")
    assert r8.smem_used_kb == 274
    assert r8.smem_overflow is True


def test_tma_pingpong_dominates_all_baselines_h100_and_b200():
    for arch in (h100_spec(), b200_spec()):
        for sh in standard_shapes():
            pp = simulate_kernel(arch, sh, "TMAPingPong-GEMM")
            dbl = simulate_kernel(arch, sh, "Sync-DoubleBuffer")
            sgl = simulate_kernel(arch, sh, "Naive-SingleBuffer")
            ovf = simulate_kernel(arch, sh, "OverStaged-Spill")
            assert pp.smem_overflow is False
            assert pp.reg_spills_per_cons_thread == 0
            assert pp.tma_stall_cycles_per_tile == 0.0
            assert pp.achieved_tflops > dbl.achieved_tflops > sgl.achieved_tflops
            assert pp.achieved_tflops > ovf.achieved_tflops


def test_tma_stall_monotone_decreasing_with_stages():
    b200 = b200_spec()
    sh = _shape("8192x8192x8192")
    stalls = [simulate_kernel(b200, sh, "TMAPingPong-GEMM", s_buf=s).tma_stall_cycles_per_tile for s in (2, 3, 4, 5, 6)]
    for a, b in zip(stalls, stalls[1:]):
        assert b <= a
    assert stalls[0] > 0.0
    assert stalls[-1] == 0.0


def test_b200_requires_deeper_circular_buffer_than_h100():
    sh = _shape("8192x8192x8192")
    r_h100 = simulate_kernel(h100_spec(), sh, "TMAPingPong-GEMM")
    r_b200 = simulate_kernel(b200_spec(), sh, "TMAPingPong-GEMM")
    assert r_b200.s_buf > r_h100.s_buf
    assert r_b200.achieved_tflops > 2.0 * r_h100.achieved_tflops


def test_pingpong_hides_epilogue_on_large_shapes_but_not_skinny_m():
    h100 = h100_spec()
    large = simulate_kernel(h100, _shape("16384x8192x4096"), "TMAPingPong-GEMM")
    skinny = simulate_kernel(h100, _shape("128x8192x8192"), "TMAPingPong-GEMM")
    assert large.epilogue_hidden_pct > 95.0
    assert skinny.epilogue_hidden_pct == 0.0


def test_setmaxnreg_eliminates_hopper_register_spills():
    h100 = h100_spec()
    sh = _shape("4096x4096x4096")
    sync_dbl = simulate_kernel(h100, sh, "Sync-DoubleBuffer")
    pp = simulate_kernel(h100, sh, "TMAPingPong-GEMM")
    assert sync_dbl.reg_spills_per_cons_thread == 40
    assert pp.reg_spills_per_cons_thread == 0


def test_h100_and_b200_peak_utilization_exceeds_84_pct_on_8k():
    sh = _shape("8192x8192x8192")
    r_h100 = simulate_kernel(h100_spec(), sh, "TMAPingPong-GEMM")
    r_b200 = simulate_kernel(b200_spec(), sh, "TMAPingPong-GEMM")
    assert r_h100.peak_util_pct >= 84.0
    assert r_b200.peak_util_pct >= 84.0
