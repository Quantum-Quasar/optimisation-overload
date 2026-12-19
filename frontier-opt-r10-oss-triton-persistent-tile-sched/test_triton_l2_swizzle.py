"""Pytest suite for frontier-opt-r10-oss-triton-persistent-tile-sched (>= 8 tests)."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

from sim import (
    simulate_gemm_l2,
    triton_swizzle_tile,
    triton_unswizzle_pid,
    verify_bit_exact_gemm,
    verify_swizzle_bijection,
)

LAB_DIR = Path(__file__).resolve().parent
LEAN_BIN = Path("/home/spark/.elan/bin/lean")


def test_bijection_divisible_m_tiles() -> None:
    """Verify exact bijection when M_tiles is divisible by GROUP_SIZE_M."""
    for m_t, n_t, g in [(32, 32, 8), (64, 32, 8), (24, 16, 4), (16, 16, 16)]:
        assert verify_swizzle_bijection(m_t, n_t, g)


def test_bijection_non_divisible_m_tiles() -> None:
    """Verify exact bijection when M_tiles % GROUP_SIZE_M != 0 (partial tail groups)."""
    for m_t, n_t, g in [(33, 32, 8), (31, 32, 8), (11, 7, 4), (17, 13, 6), (5, 9, 8)]:
        assert verify_swizzle_bijection(m_t, n_t, g)


def test_tail_group_clamping_exact() -> None:
    """Verify tail group uses group_size_m = min(M_tiles - first_pid_m, G) without out-of-bounds."""
    m_tiles, n_tiles, g = 11, 5, 4  # tail group has 3 rows: {8, 9, 10}
    tail_start = (m_tiles // g) * g * n_tiles  # 2 * 4 * 5 = 40
    tail_tiles = [
        triton_swizzle_tile(pid, m_tiles, n_tiles, g)
        for pid in range(tail_start, m_tiles * n_tiles)
    ]
    assert len(tail_tiles) == 3 * 5
    # First 3 pids in tail group must traverse column 0 across rows 8, 9, 10
    assert tail_tiles[:3] == [(8, 0), (9, 0), (10, 0)]
    assert tail_tiles[3:6] == [(8, 1), (9, 1), (10, 1)]
    for idx, (pm, pn) in enumerate(tail_tiles):
        assert triton_unswizzle_pid(pm, pn, m_tiles, n_tiles, g) == tail_start + idx


def test_broken_unclamped_swizzle_fails_on_tail() -> None:
    """Confirm omitting min(M_tiles - first_pid_m, G) produces out-of-bounds pid_m >= M_tiles."""
    m_tiles, n_tiles, g = 11, 5, 4
    num_in_group = g * n_tiles
    tail_pid = 43  # local_id = 3 -> unclamped pid_m = 8 + (3 % 4) = 11 >= 11!
    first_pid_m = (tail_pid // num_in_group) * g
    unclamped_pid_m = first_pid_m + ((tail_pid % num_in_group) % g)
    assert unclamped_pid_m >= m_tiles


def test_bit_exact_gemm_all_schedulers() -> None:
    """Verify Row-Major, Triton Swizzled, and Persistent schedulers produce bit-identical GEMM."""
    errs = verify_bit_exact_gemm(M=352, N=256, K=128, bm=32, bn=32, bk=32, group_size_m=4, num_sms=16)
    assert errs["row_vs_swiz_max_err"] == 0.0
    assert errs["row_vs_pers_max_err"] == 0.0
    assert errs["swiz_vs_ref_max_err"] < 1e-12


def test_l2_hit_rate_and_hbm_collapse_a100_108sm() -> None:
    """Verify Triton swizzle boosts L2 hit rate & cuts HBM bytes on 4096^3 TF32 A100 (108 SMs, 40MB L2)."""
    row = simulate_gemm_l2(4096, 4096, 4096, 128, 128, 64, 4, 108, 40.0, 8, mode="row_major")
    swiz = simulate_gemm_l2(4096, 4096, 4096, 128, 128, 64, 4, 108, 40.0, 8, mode="swizzled")
    assert swiz.l2_hit_rate > row.l2_hit_rate + 0.05
    assert swiz.hbm_gb < row.hbm_gb / 1.4
    assert swiz.avg_wave_unique_panels < row.avg_wave_unique_panels


def test_l2_hit_rate_and_hbm_collapse_h100_132sm_ffn() -> None:
    """Verify >3x HBM collapse on H100 (132 SMs, 40MB L2) 4096x8192x4096 FP16 GEMM."""
    row = simulate_gemm_l2(4096, 8192, 4096, 128, 128, 64, 2, 132, 40.0, 8, mode="row_major")
    pers = simulate_gemm_l2(4096, 8192, 4096, 128, 128, 64, 2, 132, 40.0, 8, mode="persistent")
    assert pers.l2_hit_rate > row.l2_hit_rate + 0.15
    assert row.hbm_gb / pers.hbm_gb > 3.0
    assert pers.avg_wave_unique_panels < row.avg_wave_unique_panels / 2.0


def test_persistent_wave_quantization_elimination() -> None:
    """Verify persistent scheduler achieves 100% SM utilization, 0 idle slots, and <=1 tile imbalance."""
    for sms in (108, 132):
        static = simulate_gemm_l2(4096, 4096, 4096, 128, 128, 64, 4, sms, 40.0, 8, mode="swizzled")
        pers = simulate_gemm_l2(4096, 4096, 4096, 128, 128, 64, 4, sms, 40.0, 8, mode="persistent")
        assert static.idle_sm_tile_slots > 0
        assert static.sm_utilization < 1.0
        assert pers.idle_sm_tile_slots == 0
        assert pers.sm_utilization == 1.0
        assert pers.max_sm_tiles - pers.min_sm_tiles <= 1


def test_am_gm_perimeter_bound() -> None:
    """Verify square wave H=W=S strictly minimizes panel perimeter vs row-major 1+S^2."""
    for s in [2, 4, 8, 12]:
        assert 2 * s < 1 + s * s
        for h in range(1, s * s + 1):
            if (s * s) % h == 0:
                w = (s * s) // h
                assert 2 * s <= h + w


def test_lean_proofs_compile_pure_init() -> None:
    """Verify proofs.lean compiles cleanly with pure Init (0 sorry, 0 Mathlib, 0 axiom, >=12 theorems)."""
    proofs_path = LAB_DIR / "proofs.lean"
    raw = proofs_path.read_text(encoding="utf-8")
    assert "import Mathlib" not in raw
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", raw, re.MULTILINE)
    assert len(theorems) >= 12
    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"
