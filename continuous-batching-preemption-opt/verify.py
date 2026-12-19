#!/usr/bin/env python3
"""Deterministic verification entrypoint for `continuous-batching-preemption-opt` (Wave 18).

Checks:
1. Pure Lean 4 `Init` proofs (`proofs.lean`) via `$HOME/.elan/bin/lean` (0 sorry, 0 Mathlib, 0 custom axioms, >= 6 theorems).
2. Exact analytical swap-vs-recompute crossover `L* = 3000.0` tokens (`h = 0.0`) and exact integer parity with `proofs.lean`.
3. Prefix-hit crossover shift and hybrid-min dominance across `L in [256 .. 16384]`.
4. Full 4-policy continuous-batching benchmark suite across mixed, short-burst, long-burst, and overload regimes.
5. Hard HBM KV-cache capacity invariant (`used_blocks <= capacity_blocks`, 0 violations across all runs).
6. All 3 `[NOT PROMISING]` graveyard `breaks_at` thresholds:
   - Always-Swap PCIe5 thrashing at short `L < L* = 3000`
   - Always-Recompute quadratic TTFT blowup at long `L > L* = 3000`
   - Naive FCFS without admission control KV live-lock at `rho > 1.05` (full collapse by `rho = 1.15..1.25`)
7. Total CPU runtime budget (< 20s).

Exits 0 on PASS, non-zero on FAIL.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from hardware_model import (
    DEFAULT_HW,
    exact_crossover_length,
    recompute_cost_ms,
    scaled_integer_costs,
    select_preemption_mode,
    swap_cost_ms,
)
from scheduler import run_benchmark_suite, run_graveyard_sweeps


def verify_lean_proofs() -> None:
    """Compile proofs.lean and verify zero sorry, zero Mathlib, zero custom axioms, >= 6 theorems."""
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    src = proofs_path.read_text(encoding="utf-8")

    assert "import Mathlib" not in src, "proofs.lean must NOT import Mathlib"
    assert not re.search(r"\bsorry\b", src), "proofs.lean must contain ZERO sorry"
    assert not re.search(r"^\s*axiom\b", src, re.MULTILINE), "proofs.lean must contain ZERO custom axioms"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", src, re.MULTILINE)
    assert len(theorems) >= 6, f"Expected >= 6 theorems in proofs.lean, found {len(theorems)}"

    lean_bin = os.path.expanduser("~/.elan/bin/lean")
    if not os.path.exists(lean_bin):
        found = shutil.which("lean")
        assert found is not None, "Lean 4 binary not found at ~/.elan/bin/lean or on PATH"
        lean_bin = found

    t0 = time.perf_counter()
    proc = subprocess.run(
        [lean_bin, str(proofs_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    dt = time.perf_counter() - t0
    assert proc.returncode == 0, (
        f"Lean 4 verification failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    )
    print(f"[PASS] Lean 4 proofs verified ({len(theorems)} theorems, 0 sorry, 0 axioms, {dt:.2f}s)")


def verify_exact_crossover() -> None:
    """Verify exact L* = 3000.0 crossover, Lean 4 integer parity, and prefix-hit shift."""
    l_star = exact_crossover_length(DEFAULT_HW, prefix_hit_ratio=0.0)
    assert abs(l_star - 3000.0) < 1e-9, f"Expected exact L* = 3000.0, got {l_star}"

    ts_at = swap_cost_ms(3000, prefix_cached=0, hw=DEFAULT_HW)
    tr_at = recompute_cost_ms(3000, prefix_cached=0, hw=DEFAULT_HW)
    assert abs(ts_at - 49.70) < 1e-12 and abs(tr_at - 49.70) < 1e-12, (
        f"Expected exact 49.70 ms tie at L*=3000, got swap={ts_at}, recomp={tr_at}"
    )

    # Check exact scaled-integer parity with proofs.lean across L in [256 .. 16384]
    for L in [256, 512, 1024, 2048, 2999, 3000, 3001, 4096, 8192, 12288, 16384]:
        s_int, r_int = scaled_integer_costs(L)
        s_fp = swap_cost_ms(L, prefix_cached=0, hw=DEFAULT_HW)
        r_fp = recompute_cost_ms(L, prefix_cached=0, hw=DEFAULT_HW)
        assert abs(s_int / 2e6 - s_fp) < 1e-11, f"Swap FP64/int mismatch at L={L}"
        assert abs(r_int / 2e6 - r_fp) < 1e-11, f"Recomp FP64/int mismatch at L={L}"
        mode = select_preemption_mode(L, prefix_cached=0, hw=DEFAULT_HW)
        if L < 3000:
            assert r_fp < s_fp and mode == "RECOMPUTE", f"Expected RECOMPUTE at L={L} < L*"
        elif L > 3000:
            assert s_fp < r_fp and mode == "SWAP", f"Expected SWAP at L={L} > L*"
        else:
            assert s_int == r_int == 99_400_000, f"Expected exact integer tie at L=3000"

    # Check prefix-hit regime inversion: at L=3200 (> L*=3000) with 95% prefix hit (L_p=3040),
    # uncached suffix is only 160 tokens, so RECOMPUTE beats SWAP!
    assert select_preemption_mode(3200, prefix_cached=0, hw=DEFAULT_HW) == "SWAP"
    assert select_preemption_mode(3200, prefix_cached=3040, hw=DEFAULT_HW) == "RECOMPUTE"

    print(
        f"[PASS] Exact crossover L* = {l_star:.1f} tokens (T_swap = T_recomp = {ts_at:.2f} ms, "
        f"exact Lean 4 integer parity < 1e-11)"
    )


def verify_benchmarks_and_graveyard() -> None:
    """Verify all 4 policies across benchmark regimes and all 3 graveyard breaks_at thresholds."""
    suite = run_benchmark_suite(seed=42)

    # Hard HBM capacity invariant across every single run
    for regime, pols in suite.items():
        for pol, res in pols.items():
            assert res.hbm_invariant_violations == 0, (
                f"HBM capacity invariant violated for {pol}@{regime}: {res.hbm_invariant_violations}"
            )
            assert res.max_hbm_blocks_used <= res.hbm_capacity_blocks

    # C1: HybridPreempt-SLO wins on mixed_bursty and cuts preemption overhead > 5x across all regimes
    mix = suite["mixed_bursty"]
    h_mix = mix["hybrid_preempt_slo"]
    r_mix = mix["always_recompute"]
    s_mix = mix["always_swap"]
    n_mix = mix["naive_fcfs_no_admission"]
    assert h_mix.goodput_pct > r_mix.goodput_pct, "Hybrid must beat Always-Recompute goodput on mixed_bursty"
    assert h_mix.goodput_pct > s_mix.goodput_pct, "Hybrid must beat Always-Swap goodput on mixed_bursty"
    assert h_mix.goodput_pct > n_mix.goodput_pct, "Hybrid must beat Naive-FCFS goodput on mixed_bursty"
    assert h_mix.p95_ttft_ms < r_mix.p95_ttft_ms * 0.75, "Hybrid must cut P95 TTFT >25% on mixed_bursty"
    assert h_mix.total_preemption_overhead_ms < r_mix.total_preemption_overhead_ms * 0.10
    assert h_mix.total_preemption_overhead_ms < s_mix.total_preemption_overhead_ms * 0.10
    assert h_mix.partial_preemptions > 0 and h_mix.swap_preemptions > 0 and h_mix.recompute_preemptions > 0
    print(
        f"[PASS] C1 (HybridPreempt-SLO mixed_bursty): goodput={h_mix.goodput_pct:.1f}% "
        f"(vs {r_mix.goodput_pct:.1f}% recomp, {s_mix.goodput_pct:.1f}% swap, {n_mix.goodput_pct:.1f}% naive), "
        f"P95 TTFT={h_mix.p95_ttft_ms:.1f}ms (-{(1 - h_mix.p95_ttft_ms / r_mix.p95_ttft_ms)*100:.1f}%), "
        f"preempt overhead={h_mix.total_preemption_overhead_ms:.1f}ms ({r_mix.total_preemption_overhead_ms / h_mix.total_preemption_overhead_ms:.1f}x lower)"
    )

    # C2 (Graveyard 1): Always-Swap PCIe5 thrashing at short L < L* = 3000
    short = suite["short_burst_lt_Lstar"]
    h_short = short["hybrid_preempt_slo"]
    s_short = short["always_swap"]
    r_short = short["always_recompute"]
    assert s_short.goodput_pct < r_short.goodput_pct < h_short.goodput_pct
    assert s_short.total_preemption_overhead_ms > r_short.total_preemption_overhead_ms
    assert s_short.total_preemption_overhead_ms > h_short.total_preemption_overhead_ms * 4.5
    assert h_short.swap_preemptions == 0 and h_short.recompute_preemptions > 0
    t_s256 = swap_cost_ms(256, concurrent_swaps=1)
    t_s256_4x = swap_cost_ms(256, concurrent_swaps=4)
    t_r256 = recompute_cost_ms(256)
    assert t_s256 / t_r256 > 1.70 and t_s256_4x / t_r256 > 3.50
    print(
        f"[PASS] C2 (Graveyard 1 Always-Swap L < L*=3000): L=256 swap/recomp={t_s256/t_r256:.2f}x "
        f"({t_s256_4x/t_r256:.2f}x under 4-way PCIe5 contention); short_burst goodput={s_short.goodput_pct:.1f}% "
        f"vs Hybrid {h_short.goodput_pct:.1f}%, overhead {s_short.total_preemption_overhead_ms:.1f}ms vs {h_short.total_preemption_overhead_ms:.1f}ms"
    )

    # C3 (Graveyard 2): Always-Recompute TTFT blowup at long L > L* = 3000
    long_r = suite["long_burst_gt_Lstar"]
    h_long = long_r["hybrid_preempt_slo"]
    r_long = long_r["always_recompute"]
    assert h_long.goodput_pct >= r_long.goodput_pct
    assert r_long.total_preemption_overhead_ms > h_long.total_preemption_overhead_ms * 6.0
    assert h_long.swap_preemptions > 0
    t_r12k = recompute_cost_ms(12288)
    t_s12k = swap_cost_ms(12288)
    assert t_r12k > 350.0 and t_r12k / t_s12k > 1.85
    print(
        f"[PASS] C3 (Graveyard 2 Always-Recompute L > L*=3000): L=12288 recomp={t_r12k:.1f}ms "
        f"({t_r12k/t_s12k:.2f}x slower than swap {t_s12k:.1f}ms, single preemption blows 350ms TTFT SLO); "
        f"long_burst overhead {r_long.total_preemption_overhead_ms:.1f}ms vs Hybrid {h_long.total_preemption_overhead_ms:.1f}ms"
    )

    # C4 (Graveyard 3): Naive FCFS without admission control KV live-lock at rho > 1.05
    gy = run_graveyard_sweeps(seed=42)
    rho_map = {row["rho"]: row for row in gy["rho_sweep"]}
    for rho, row in rho_map.items():
        assert row["naive"].hbm_invariant_violations == 0
        assert row["hybrid"].hbm_invariant_violations == 0

    # Below cliff (rho <= 1.00): Naive completes 100% with low waste
    assert rho_map[0.95]["naive"].completed_requests == 120
    assert rho_map[0.95]["naive"].wasted_work_ratio < 0.05
    # Above cliff (rho = 1.15 and 1.25 > 1.05): Naive collapses into KV live-lock
    n115 = rho_map[1.15]["naive"]
    h115 = rho_map[1.15]["hybrid"]
    n125 = rho_map[1.25]["naive"]
    h125 = rho_map[1.25]["hybrid"]
    assert n115.preemption_count > 1000 and n115.wasted_work_ratio > 0.50
    assert n115.unfinished_requests >= 20 and n115.p95_tpot_ms > 200.0
    assert h115.completed_requests == 120 and h115.wasted_work_ratio < 0.01
    assert h115.goodput_pct > n115.goodput_pct
    assert n125.wasted_work_ratio > 0.60 and h125.goodput_pct > n125.goodput_pct + 15.0
    print(
        f"[PASS] C4 (Graveyard 3 Naive FCFS No-Admission rho > 1.05): "
        f"rho=1.15 naive pre={n115.preemption_count}, waste={n115.wasted_work_ratio*100:.1f}%, "
        f"P95 TPOT={n115.p95_tpot_ms:.1f}ms, starved={n115.unfinished_requests}/120 vs "
        f"Hybrid pre={h115.preemption_count}, waste={h115.wasted_work_ratio*100:.1f}%, "
        f"120/120 done; rho=1.25 goodput {h125.goodput_pct:.1f}% vs {n125.goodput_pct:.1f}%"
    )


def main() -> None:
    t0 = time.perf_counter()
    verify_lean_proofs()
    verify_exact_crossover()
    verify_benchmarks_and_graveyard()
    elapsed = time.perf_counter() - t0
    assert elapsed < 20.0, f"verify.py exceeded 20s CPU budget: {elapsed:.2f}s"
    print(f"\nALL CHECKS PASSED in {elapsed:.2f}s (< 20s budget).")


if __name__ == "__main__":
    main()
