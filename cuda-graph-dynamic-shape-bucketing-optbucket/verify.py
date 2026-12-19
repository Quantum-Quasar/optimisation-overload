#!/usr/bin/env python3
"""Deterministic verification script for cuda-graph-dynamic-shape-bucketing-optbucket."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from hardware_model import DEFAULT_SPEC  # noqa: E402
from simulator import (  # noqa: E402
    run_benchmark_suite,
    run_dp_monotonicity_sweep,
    run_exact_parity_suite,
)
from workloads import make_bimodal_rag_distribution, make_zipfian_distribution  # noqa: E402


def find_lean() -> str | None:
    cand = Path.home() / ".elan" / "bin" / "lean"
    if cand.exists():
        return str(cand)
    return shutil.which("lean")


def main() -> int:
    t0 = time.perf_counter()
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        status = "PASS" if cond else "FAIL"
        print(f"[{status}] {msg}")
        if not cond:
            failures.append(msg)

    # 1. Exact O(K N^2) DP vs exhaustive brute-force parity
    parity_results = run_exact_parity_suite(spec=DEFAULT_SPEC)
    max_diff = max(r.abs_diff_us for r in parity_results)
    all_parity = all(r.abs_diff_us < 1e-12 for r in parity_results)
    check(
        all_parity and len(parity_results) == 4,
        f"Exact DP vs brute-force parity across 4 instances (N=12..16, K=3..4): max_abs_diff={max_diff:.2e} us",
    )

    # 2. DP monotonicity in bucket budget K & strict HBM cap compliance
    for name, dist in (
        ("bimodal_rag", make_bimodal_rag_distribution()),
        ("zipfian", make_zipfian_distribution()),
    ):
        sweep = run_dp_monotonicity_sweep(dist, spec=DEFAULT_SPEC)
        mono = all(
            sweep[i + 1][1].mean_latency_us <= sweep[i][1].mean_latency_us + 1e-12
            for i in range(len(sweep) - 1)
        )
        hbm_ok = all(
            (not ev.hbm_oom) and ev.graph_hbm_mb <= DEFAULT_SPEC.graph_hbm_cap_mb + 1e-9
            for _, ev in sweep
        )
        check(
            mono and hbm_ok,
            f"DP K-monotonicity & HBM cap ({name}): K=0 ({sweep[0][1].mean_latency_us:.2f}us) -> K=16 ({sweep[-1][1].mean_latency_us:.2f}us), 0 OOM",
        )

    # 3. Full benchmark suite
    res = run_benchmark_suite(seed=42, spec=DEFAULT_SPEC)

    # Claim C1: Zipfian K=8 and K=16
    z8 = res["zipfian_k8"]
    z16 = res["zipfian_k16"]
    sp_z_eager = z8["eager"].mean_latency_us / z8["opt_bucket_dp"].mean_latency_us
    sp_z_lin = z8["linear_uniform"].mean_latency_us / z8["opt_bucket_dp"].mean_latency_us
    sp_z_p2 = z8["power_of_2"].mean_latency_us / z8["opt_bucket_dp"].mean_latency_us
    gap_z16_pct = 100.0 * (z16["opt_bucket_dp"].mean_latency_us - z16["unbounded_per_shape"].mean_latency_us) / z16["unbounded_per_shape"].mean_latency_us
    check(
        (not z8["opt_bucket_dp"].hbm_oom)
        and (not z16["opt_bucket_dp"].hbm_oom)
        and sp_z_eager > 1.80
        and sp_z_lin > 1.70
        and sp_z_p2 > 1.08
        and gap_z16_pct < 1.0,
        (
            f"C1 Zipfian: OptBucket(K=8)={z8['opt_bucket_dp'].mean_latency_us:.2f}us "
            f"({sp_z_eager:.2f}x vs Eager, {sp_z_lin:.2f}x vs Linear, {sp_z_p2:.2f}x vs Pow2); "
            f"K=16 within {gap_z16_pct:.2f}% of infeasible unbounded oracle"
        ),
    )

    # Claim C2: Bimodal RAG K=8 and K=16
    b8 = res["bimodal_rag_k8"]
    b16 = res["bimodal_rag_k16"]
    sp_b_p2 = b8["power_of_2"].mean_latency_us / b8["opt_bucket_dp"].mean_latency_us
    sp_b_lin = b8["linear_uniform"].mean_latency_us / b8["opt_bucket_dp"].mean_latency_us
    check(
        (not b8["opt_bucket_dp"].hbm_oom)
        and (not b16["opt_bucket_dp"].hbm_oom)
        and sp_b_p2 > 1.35
        and sp_b_lin > 1.18
        and b8["opt_bucket_dp"].mean_padding_waste_pct < 1.5
        and b8["power_of_2"].mean_padding_waste_pct > 38.0,
        (
            f"C2 Bimodal RAG: OptBucket(K=8)={b8['opt_bucket_dp'].mean_latency_us:.2f}us (waste={b8['opt_bucket_dp'].mean_padding_waste_pct:.2f}%) "
            f"-> {sp_b_p2:.2f}x vs Pow2 ({b8['power_of_2'].mean_latency_us:.2f}us, waste={b8['power_of_2'].mean_padding_waste_pct:.2f}%), "
            f"{sp_b_lin:.2f}x vs Linear ({b8['linear_uniform'].mean_latency_us:.2f}us)"
        ),
    )

    # Claim C3: Uniform K=8 and K=16
    u8 = res["uniform_k8"]
    sp_u_p2 = u8["power_of_2"].mean_latency_us / u8["opt_bucket_dp"].mean_latency_us
    sp_u_lin = u8["linear_uniform"].mean_latency_us / u8["opt_bucket_dp"].mean_latency_us
    check(
        (not u8["opt_bucket_dp"].hbm_oom)
        and sp_u_p2 > 1.20
        and sp_u_lin > 1.05
        and u8["opt_bucket_dp"].mean_latency_us < u8["eager"].mean_latency_us,
        (
            f"C3 Uniform: OptBucket(K=8)={u8['opt_bucket_dp'].mean_latency_us:.2f}us "
            f"-> {sp_u_p2:.2f}x vs Pow2 ({u8['power_of_2'].mean_latency_us:.2f}us), "
            f"{sp_u_lin:.2f}x vs Linear ({u8['linear_uniform'].mean_latency_us:.2f}us)"
        ),
    )

    # Graveyard C5: Power-of-2 padding waste on unimodal peak B in [65, 68]
    adv = res["adversarial_pow2_peak"]
    p2_adv = adv["power_of_2"]
    opt_adv = adv["opt_bucket_dp"]
    eager_adv = adv["eager"]
    check(
        p2_adv.mean_padding_waste_pct > 45.0
        and p2_adv.mean_latency_us > opt_adv.mean_latency_us * 1.60
        and p2_adv.mean_latency_us > eager_adv.mean_latency_us,
        (
            f"C5 Graveyard [Pow2 Adversarial Peak B=65..68]: Pow2 waste={p2_adv.mean_padding_waste_pct:.2f}% "
            f"({p2_adv.mean_latency_us:.2f}us vs OptBucket {opt_adv.mean_latency_us:.2f}us, "
            f"{p2_adv.mean_latency_us / opt_adv.mean_latency_us:.2f}x slower, slower than Eager {eager_adv.mean_latency_us:.2f}us)"
        ),
    )

    # Graveyard C6: Unbounded per-shape graph capture HBM OOM
    hc = res["high_cardinality_2d"]
    unb_hc = hc["unbounded_per_shape"]
    opt_hc = hc["opt_bucket_dp"]
    check(
        unb_hc.hbm_oom
        and unb_hc.graph_hbm_mb > DEFAULT_SPEC.graph_hbm_cap_mb
        and unb_hc.total_hbm_gb > DEFAULT_SPEC.hbm_total_gb
        and (not opt_hc.hbm_oom)
        and DEFAULT_SPEC.is_oom(DEFAULT_SPEC.max_captured_graphs + 1)
        and (not DEFAULT_SPEC.is_oom(DEFAULT_SPEC.max_captured_graphs)),
        (
            f"C6 Graveyard [Unbounded Capture HBM OOM]: breaks_at N={DEFAULT_SPEC.max_captured_graphs + 1} "
            f"(N=64 -> {unb_hc.graph_hbm_mb:.0f}MB pool, {unb_hc.total_hbm_gb:.2f}GB > 80.0GB OOM) "
            f"vs OptBucket {opt_hc.graph_hbm_mb:.0f}MB ({opt_hc.total_hbm_gb:.2f}GB, 0 OOM)"
        ),
    )

    # Graveyard C7: Eager CPU launch wall at small B < B_cross
    sb = res["small_batch_decode"]
    eag_sb = sb["eager"]
    opt_sb = sb["opt_bucket_dp"]
    check(
        abs(eag_sb.mean_latency_us - DEFAULT_SPEC.eager_cpu_wall_us) < 1e-9
        and eag_sb.mean_latency_us / opt_sb.mean_latency_us > 2.0,
        (
            f"C7 Graveyard [Eager Launch Wall B < {DEFAULT_SPEC.crossover_tokens():.0f}]: "
            f"Eager={eag_sb.mean_latency_us:.2f}us vs OptBucket={opt_sb.mean_latency_us:.2f}us "
            f"({eag_sb.mean_latency_us / opt_sb.mean_latency_us:.2f}x slower)"
        ),
    )

    # Graveyard C8: Linear uniform padding tax on Zipfian skew
    check(
        z8["linear_uniform"].mean_padding_waste_pct > 80.0
        and z8["linear_uniform"].mean_latency_us / z8["opt_bucket_dp"].mean_latency_us > 1.70,
        (
            f"C8 Graveyard [Linear Uniform Zipfian Waste]: Linear(K=8) waste={z8['linear_uniform'].mean_padding_waste_pct:.2f}% "
            f"({z8['linear_uniform'].mean_latency_us:.2f}us vs OptBucket {z8['opt_bucket_dp'].mean_latency_us:.2f}us)"
        ),
    )

    # 4. Canonical claim.json v1 validation
    claim_path = HERE / "claim.json"
    claim_data = json.loads(claim_path.read_text())
    not_prom = [c for c in claim_data.get("claims", []) if c.get("verdict") == "NOT_PROMISING"]
    check(
        claim_data.get("schema_version") == "1.0"
        and claim_data.get("lab") == "cuda-graph-dynamic-shape-bucketing-optbucket"
        and len(claim_data.get("claims", [])) >= 6
        and len(not_prom) >= 3,
        f"Canonical claim.json v1 valid ({len(claim_data.get('claims', []))} claims, {len(not_prom)} NOT_PROMISING)",
    )

    # 5. Lean 4 pure Init proofs check
    lean_bin = find_lean()
    proofs_path = HERE / "proofs.lean"
    check(lean_bin is not None and proofs_path.exists(), f"Lean 4 binary & proofs.lean present ({lean_bin})")
    if lean_bin and proofs_path.exists():
        raw = proofs_path.read_text()
        txt = re.sub(r"/-.*?-/", "", raw, flags=re.S)
        txt = re.sub(r"--.*", "", txt)
        has_sorry = bool(re.search(r"\bsorry\b", txt))
        has_mathlib = bool(re.search(r"\bimport\s+Mathlib\b", txt))
        has_axiom = bool(re.search(r"\baxiom\b", txt))
        thm_count = len(re.findall(r"\btheorem\s+", txt))
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, timeout=60)
        check(
            proc.returncode == 0 and not has_sorry and not has_mathlib and not has_axiom and thm_count >= 6,
            f"Lean 4 proofs ({thm_count} theorems): rc={proc.returncode}, sorry={has_sorry}, mathlib={has_mathlib}, axiom={has_axiom}",
        )

    elapsed = time.perf_counter() - t0
    check(elapsed < 20.0, f"Runtime budget <20s satisfied ({elapsed:.2f}s)")
    print(f"\nElapsed: {elapsed:.2f}s | Failures: {len(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
