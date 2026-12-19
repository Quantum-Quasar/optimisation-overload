"""Unit and parity tests for `continuous-batching-preemption-opt` (Wave 18).

Run with:
    python3 -m pytest continuous-batching-preemption-opt/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from hardware_model import (
    DEFAULT_HW,
    exact_crossover_length,
    partial_chunk_recompute_cost_ms,
    partial_chunk_swap_cost_ms,
    recompute_cost_ms,
    scaled_integer_costs,
    select_preemption_mode,
    swap_cost_ms,
)
from scheduler import run_benchmark_suite, run_graveyard_sweeps, simulate_policy
from workload import generate_workload


def test_exact_crossover_and_integer_parity() -> None:
    l_star = exact_crossover_length(DEFAULT_HW, prefix_hit_ratio=0.0)
    assert abs(l_star - 3000.0) < 1e-9

    ts = swap_cost_ms(3000, prefix_cached=0, hw=DEFAULT_HW)
    tr = recompute_cost_ms(3000, prefix_cached=0, hw=DEFAULT_HW)
    assert abs(ts - 49.70) < 1e-12
    assert abs(tr - 49.70) < 1e-12

    s_int, r_int = scaled_integer_costs(3000)
    assert s_int == r_int == 99_400_000

    assert select_preemption_mode(2999) == "RECOMPUTE"
    assert select_preemption_mode(3001) == "SWAP"


def test_prefix_hit_reduces_cost_and_shifts_mode() -> None:
    # Prefix caching strictly lowers both swap and recompute costs
    assert swap_cost_ms(4096, prefix_cached=2048) < swap_cost_ms(4096, prefix_cached=0)
    assert recompute_cost_ms(4096, prefix_cached=2048) < recompute_cost_ms(4096, prefix_cached=0)

    # At L=3200 (> L*=3000), h=0 chooses SWAP, but 95% prefix hit (L_u=160) flips back to RECOMPUTE
    assert select_preemption_mode(3200, prefix_cached=0) == "SWAP"
    assert select_preemption_mode(3200, prefix_cached=3040) == "RECOMPUTE"


def test_partial_chunk_strictly_cheaper_than_full_eviction() -> None:
    L = 4096
    evict_tok = 512
    assert partial_chunk_swap_cost_ms(evict_tok) < swap_cost_ms(L)
    assert partial_chunk_recompute_cost_ms(L, evict_tok) < recompute_cost_ms(L)


def test_hybrid_min_dominance_on_mixed_lengths() -> None:
    lengths = [256, 512, 1024, 2048, 4096, 8192, 12288]
    tot_swap = sum(swap_cost_ms(L) for L in lengths)
    tot_recomp = sum(recompute_cost_ms(L) for L in lengths)
    tot_hybrid = sum(min(swap_cost_ms(L), recompute_cost_ms(L)) for L in lengths)
    assert tot_hybrid < tot_swap
    assert tot_hybrid < tot_recomp


def test_determinism_and_hbm_capacity_invariant() -> None:
    reqs = generate_workload(num_requests=80, seed=123, load_factor=0.95, regime="mixed")
    r1 = simulate_policy(reqs, "hybrid_preempt_slo")
    r2 = simulate_policy(reqs, "hybrid_preempt_slo")
    assert r1 == r2
    assert r1.hbm_invariant_violations == 0
    assert r1.max_hbm_blocks_used <= r1.hbm_capacity_blocks


def test_benchmark_suite_hybrid_dominance() -> None:
    suite = run_benchmark_suite(seed=42)
    mix = suite["mixed_bursty"]
    h = mix["hybrid_preempt_slo"]
    for baseline in ("always_recompute", "always_swap", "naive_fcfs_no_admission"):
        b = mix[baseline]
        assert b.hbm_invariant_violations == 0
        assert h.goodput_pct > b.goodput_pct
        assert h.total_preemption_overhead_ms < b.total_preemption_overhead_ms


def test_graveyard_overload_livelock_cliff() -> None:
    gy = run_graveyard_sweeps(seed=42)
    rho_map = {row["rho"]: row for row in gy["rho_sweep"]}
    assert rho_map[0.95]["naive"].wasted_work_ratio < 0.05
    assert rho_map[1.15]["naive"].wasted_work_ratio > 0.50
    assert rho_map[1.15]["naive"].preemption_count > 1000
    assert rho_map[1.15]["hybrid"].completed_requests == 120
    assert rho_map[1.15]["hybrid"].wasted_work_ratio < 0.01


def test_claim_json_schema_v1() -> None:
    claim_path = LAB_DIR / "claim.json"
    data = json.loads(claim_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0"
    assert data["lab"] == "continuous-batching-preemption-opt"
    assert len(data["claims"]) >= 4
    not_promising = [c for c in data["claims"] if c["verdict"] == "NOT_PROMISING"]
    assert len(not_promising) >= 3
