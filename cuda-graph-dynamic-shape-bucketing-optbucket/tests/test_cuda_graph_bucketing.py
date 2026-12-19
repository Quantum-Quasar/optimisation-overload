"""Pytest suite for cuda-graph-dynamic-shape-bucketing-optbucket."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from bucketing import (  # noqa: E402
    evaluate_plan,
    solve_brute_force_exact,
    solve_eager,
    solve_linear_uniform,
    solve_opt_bucket_dp,
    solve_power_of_2,
    solve_unbounded_per_shape,
)
from hardware_model import DEFAULT_SPEC, HardwareSpec  # noqa: E402
from simulator import (  # noqa: E402
    run_benchmark_suite,
    run_dp_monotonicity_sweep,
    run_exact_parity_suite,
)
from workloads import (  # noqa: E402
    make_adversarial_pow2_peak_distribution,
    make_bimodal_rag_distribution,
    make_high_cardinality_2d_distribution,
    make_small_batch_decode_distribution,
    make_small_parity_distribution,
    make_uniform_distribution,
    make_zipfian_distribution,
)


def test_hardware_model_thresholds() -> None:
    spec = DEFAULT_SPEC
    assert spec.max_captured_graphs == 16
    assert spec.crossover_tokens() == pytest.approx(38.0, abs=1e-9)
    assert not spec.is_oom(16)
    assert spec.is_oom(17)
    # Below crossover, exact graph beats eager
    assert spec.graph_step_latency_us(1) < spec.eager_step_latency_us(1)
    assert spec.eager_step_latency_us(1) == pytest.approx(2080.0)


@pytest.mark.parametrize("n,k,seed", [(10, 3, 1), (12, 3, 42), (14, 4, 42), (16, 4, 7)])
def test_exact_dp_vs_brute_force_parity(n: int, k: int, seed: int) -> None:
    dist = make_small_parity_distribution(num_shapes=n, seed=seed)
    dp_plan = solve_opt_bucket_dp(dist, DEFAULT_SPEC, k_budget=k, allow_eager_fallback=True)
    dp_ev = evaluate_plan(dist, DEFAULT_SPEC, dp_plan)
    bf_plan, bf_cost = solve_brute_force_exact(dist, DEFAULT_SPEC, k_budget=k, allow_eager_fallback=True)
    assert abs(dp_ev.mean_latency_us - bf_cost) < 1e-12
    assert len(dp_plan.buckets) <= k
    assert len(bf_plan.buckets) <= k


def test_exact_dp_strict_coverage_mode_parity() -> None:
    dist = make_small_parity_distribution(num_shapes=12, seed=99)
    dp_plan = solve_opt_bucket_dp(dist, DEFAULT_SPEC, k_budget=3, allow_eager_fallback=False)
    dp_ev = evaluate_plan(dist, DEFAULT_SPEC, dp_plan)
    _, bf_cost = solve_brute_force_exact(dist, DEFAULT_SPEC, k_budget=3, allow_eager_fallback=False)
    assert abs(dp_ev.mean_latency_us - bf_cost) < 1e-12
    assert dp_plan.buckets[-1] == dist.shapes[-1]
    assert dp_ev.eager_fallback_rate_pct == 0.0


def test_dp_monotonicity_in_bucket_count_K() -> None:
    for dist in (
        make_zipfian_distribution(),
        make_bimodal_rag_distribution(),
        make_uniform_distribution(),
    ):
        sweep = run_dp_monotonicity_sweep(dist, k_values=(0, 1, 2, 4, 8, 12, 16), spec=DEFAULT_SPEC)
        for i in range(len(sweep) - 1):
            assert sweep[i + 1][1].mean_latency_us <= sweep[i][1].mean_latency_us + 1e-12
            assert not sweep[i][1].hbm_oom
            assert sweep[i][1].graph_hbm_mb <= DEFAULT_SPEC.graph_hbm_cap_mb + 1e-9


def test_opt_bucket_beats_all_feasible_baselines() -> None:
    res = run_benchmark_suite(seed=42, spec=DEFAULT_SPEC)
    for wname in ("zipfian_k8", "zipfian_k16", "bimodal_rag_k8", "bimodal_rag_k16", "uniform_k8", "uniform_k16"):
        pols = res[wname]
        opt = pols["opt_bucket_dp"]
        assert not opt.hbm_oom
        assert opt.mean_latency_us <= pols["eager"].mean_latency_us + 1e-9
        assert opt.mean_latency_us <= pols["linear_uniform"].mean_latency_us + 1e-9
        assert opt.mean_latency_us <= pols["power_of_2"].mean_latency_us + 1e-9


def test_graveyard_pow2_adversarial_peak() -> None:
    dist = make_adversarial_pow2_peak_distribution()
    p2 = evaluate_plan(dist, DEFAULT_SPEC, solve_power_of_2(dist, DEFAULT_SPEC, k_budget=8))
    opt = evaluate_plan(dist, DEFAULT_SPEC, solve_opt_bucket_dp(dist, DEFAULT_SPEC, k_budget=8))
    assert p2.mean_padding_waste_pct > 45.0
    assert opt.mean_padding_waste_pct < 1.0
    assert p2.mean_latency_us > opt.mean_latency_us * 1.60


def test_graveyard_unbounded_capture_hbm_oom() -> None:
    dist = make_high_cardinality_2d_distribution()
    unb = evaluate_plan(dist, DEFAULT_SPEC, solve_unbounded_per_shape(dist, DEFAULT_SPEC))
    opt = evaluate_plan(dist, DEFAULT_SPEC, solve_opt_bucket_dp(dist, DEFAULT_SPEC, k_budget=16))
    assert unb.hbm_oom
    assert unb.num_captured_graphs == 64
    assert unb.graph_hbm_mb == pytest.approx(16384.0)
    assert not opt.hbm_oom
    assert opt.graph_hbm_mb <= DEFAULT_SPEC.graph_hbm_cap_mb


def test_graveyard_eager_small_batch_wall() -> None:
    dist = make_small_batch_decode_distribution()
    eag = evaluate_plan(dist, DEFAULT_SPEC, solve_eager(dist, DEFAULT_SPEC))
    opt = evaluate_plan(dist, DEFAULT_SPEC, solve_opt_bucket_dp(dist, DEFAULT_SPEC, k_budget=8))
    assert eag.mean_latency_us == pytest.approx(DEFAULT_SPEC.eager_cpu_wall_us)
    assert eag.mean_latency_us / opt.mean_latency_us > 2.0


def test_strict_hbm_cap_overrides_oversized_k_budget() -> None:
    tight_spec = HardwareSpec(graph_hbm_cap_mb=1024.0, per_graph_hbm_mb=256.0)
    assert tight_spec.max_captured_graphs == 4
    dist = make_zipfian_distribution()
    plan = solve_opt_bucket_dp(dist, tight_spec, k_budget=32)
    ev = evaluate_plan(dist, tight_spec, plan)
    assert len(plan.buckets) <= 4
    assert not ev.hbm_oom
    assert ev.graph_hbm_mb <= 1024.0


def test_claim_json_and_lean4_proofs() -> None:
    claim = json.loads((LAB_DIR / "claim.json").read_text())
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "cuda-graph-dynamic-shape-bucketing-optbucket"
    assert len([c for c in claim["claims"] if c["verdict"] == "NOT_PROMISING"]) >= 3

    lean_bin = Path.home() / ".elan" / "bin" / "lean"
    lean_cmd = str(lean_bin) if lean_bin.exists() else shutil.which("lean")
    assert lean_cmd is not None
    proofs_path = LAB_DIR / "proofs.lean"
    raw = proofs_path.read_text()
    txt = re.sub(r"/-.*?-/", "", raw, flags=re.S)
    txt = re.sub(r"--.*", "", txt)
    assert not re.search(r"\bsorry\b", txt)
    assert not re.search(r"\bimport\s+Mathlib\b", txt)
    assert not re.search(r"\baxiom\b", txt)
    assert len(re.findall(r"\btheorem\s+", txt)) >= 6
    proc = subprocess.run([lean_cmd, str(proofs_path)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr + proc.stdout
