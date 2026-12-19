"""Pytest suite for End-to-End Edge NPU Quantized Inference Simulator (`EdgeNPU-QuantSpecSim`)."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from sim import (
    KV_FORMATS,
    QUANT_FORMATS,
    SOC_PROFILES,
    InferenceConfig,
    expected_accepted_tokens,
    run_benchmark_suite,
    simulate_inference,
    simulate_thermal_transient,
)

LAB_DIR = Path(__file__).resolve().parent
LEAN_BIN = Path(os.environ.get("LEAN_BIN", "/home/spark/.elan/bin/lean"))


def test_unified_memory_oom_and_feasibility_bounds() -> None:
    """FP16 and W8A8 OOM on 8 GB mobile; NVFP4+INT4-KV fits comfortably across 8/16/32 GB."""
    suite = run_benchmark_suite(context_len=8192)
    mob = {r.config_label: r for r in suite["Mobile-8GB-5W"]}
    tab = {r.config_label: r for r in suite["Tablet-16GB-10W"]}
    pc = {r.config_label: r for r in suite["EdgePC-32GB-15W"]}

    assert not mob["FP16 + FP16-KV (AR)"].fits_memory
    assert not mob["W8A8 + FP16-KV (AR)"].fits_memory
    assert mob["NVFP4 + INT4-KV + Spec(g=4) [Ours]"].fits_memory
    assert mob["NVFP4 + INT4-KV + Spec(g=4) [Ours]"].total_mem_gb < 7.0

    assert not tab["FP16 + FP16-KV (AR)"].fits_memory
    assert tab["W8A8 + FP16-KV (AR)"].fits_memory
    assert pc["FP16 + FP16-KV (AR)"].fits_memory


def test_lpddr5x_roofline_and_speculative_amortization() -> None:
    """Speculative verification (g=4, alpha=0.78) yields >2.5x sustained speedup over W4A8 AR."""
    assert abs(expected_accepted_tokens(0.78, 4) - (1.0 - 0.78**5) / 0.22) < 1e-12
    suite = run_benchmark_suite(context_len=8192)
    for soc_name, results in suite.items():
        by_lbl = {r.config_label: r for r in results}
        ours = by_lbl["NVFP4 + INT4-KV + Spec(g=4) [Ours]"]
        w4_ar = by_lbl["W4A8 + FP16-KV (AR)"]
        assert ours.sustained_tok_s > 2.5 * w4_ar.sustained_tok_s, soc_name
        assert ours.joules_per_token < 0.40 * w4_ar.joules_per_token, soc_name


def test_thermal_governor_safety_and_dvfs_dominance() -> None:
    """Steady-state temperature never exceeds T_max=85C; adaptive DVFS beats naive hard-throttling."""
    suite = run_benchmark_suite(context_len=8192)
    for soc_name, results in suite.items():
        soc = SOC_PROFILES[soc_name]
        by_lbl = {r.config_label: r for r in results}
        for r in results:
            if r.fits_memory:
                assert r.steady_temp_c <= soc.t_max_c + 1e-6
                assert r.sustained_power_w <= soc.tdp_watts + 1e-6
        ours = by_lbl["NVFP4 + INT4-KV + Spec(g=4) [Ours]"]
        naive = by_lbl["NVFP4 + INT4-KV + NaiveThrottle"]
        assert ours.sustained_tok_s > naive.sustained_tok_s * 1.25
        assert ours.joules_per_token < naive.joules_per_token * 0.80

    # RC transient check: higher burst power throttles strictly sooner
    mob = SOC_PROFILES["Mobile-8GB-5W"]
    t_lo, _ = simulate_thermal_transient(mob, burst_power_w=7.5)
    t_hi, _ = simulate_thermal_transient(mob, burst_power_w=11.0)
    assert 0.0 < t_hi < t_lo


def test_kv_compression_unlocks_16k_context_on_8gb_mobile() -> None:
    """At 16K context on Mobile-8GB-5W, W4A8+FP16-KV OOMs while NVFP4+INT4-KV fits cleanly."""
    mob = SOC_PROFILES["Mobile-8GB-5W"]
    base = dict(model_params_b=7.5, num_layers=32, kv_heads=8, head_dim=128, context_len=16384)
    cfg_fp16_kv = InferenceConfig(
        "W4A8+FP16-KV@16K", **base,
        weight_fmt=QUANT_FORMATS["W4A8"], kv_fmt=KV_FORMATS["FP16-KV"],
        spec_gamma=0, spec_alpha=0.0, draft_params_b=0.0, thermal_governor="adaptive_dvfs",
    )
    cfg_int4_kv = InferenceConfig(
        "NVFP4+INT4-KV@16K", **base,
        weight_fmt=QUANT_FORMATS["NVFP4"], kv_fmt=KV_FORMATS["INT4-KV"],
        spec_gamma=4, spec_alpha=0.78, draft_params_b=0.35, thermal_governor="adaptive_dvfs",
    )
    r_fp16 = simulate_inference(mob, cfg_fp16_kv)
    r_int4 = simulate_inference(mob, cfg_int4_kv)
    assert not r_fp16.fits_memory
    assert r_int4.fits_memory
    assert r_int4.kv_gb < 0.30 * r_fp16.kv_gb


def test_pareto_frontier_and_graveyard_failure_modes() -> None:
    """NVFP4+INT4-KV+Spec(g=4) dominates W4A8 AR, NaiveThrottle, OverSpec(g=8), and W2A8 collapses PPL."""
    suite = run_benchmark_suite(context_len=8192)
    mob = {r.config_label: r for r in suite["Mobile-8GB-5W"]}
    ours = mob["NVFP4 + INT4-KV + Spec(g=4) [Ours]"]
    overspec = mob["NVFP4 + INT4-KV + OverSpec(g=8)"]
    w2 = mob["W2A8 + INT2-KV (Collapsed)"]

    assert ours.sustained_tok_s > 2.0 * overspec.sustained_tok_s
    assert ours.joules_per_token < 0.50 * overspec.joules_per_token
    assert w2.ppl_delta_vs_fp16 > 4.5
    assert ours.ppl_delta_vs_fp16 < 0.20


def test_determinism_across_repeated_runs() -> None:
    """Simulator produces bit-exact identical outputs across repeated invocations."""
    s1 = run_benchmark_suite(context_len=8192)
    s2 = run_benchmark_suite(context_len=8192)
    for soc_name in SOC_PROFILES:
        for r1, r2 in zip(s1[soc_name], s2[soc_name]):
            assert r1 == r2


def test_lean4_proofs_pure_and_passing() -> None:
    """Lean 4 proofs compile cleanly with pure Init, >=8 theorems, 0 sorry, 0 custom axioms."""
    proofs_path = LAB_DIR / "proofs.lean"
    text = proofs_path.read_text(encoding="utf-8")
    code_only = "\n".join(line.split("--", 1)[0] for line in text.splitlines())
    assert not re.search(r"\bimport\s+Mathlib\b", code_only)
    assert not re.search(r"\bsorry\b", code_only)
    assert not re.search(r"\baxiom\b", code_only)
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code_only, flags=re.MULTILINE)
    assert len(theorems) >= 8

    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
