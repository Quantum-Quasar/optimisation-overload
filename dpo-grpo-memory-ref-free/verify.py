#!/usr/bin/env python3
"""Deterministic verification entrypoint for `dpo-grpo-memory-ref-free/`.

Runs in <5s on CPU, checks all HBM memory savings, PCIe5 roofline stalls, DPO parity,
SimPO KL-drift/length collapse, GRPO W4A16+KL-Guard vs Naive INT2, canonical claim.json,
and machine-checked Lean 4 proofs (`proofs.lean`). Exits 0 on PASS, non-zero on FAIL.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from memory_roofline import (  # noqa: E402
    ModelHardwareConfig,
    compute_memory_breakdown,
    sweep_pcie5_cpu_offload_stall,
)
from quant_ref_sim import (  # noqa: E402
    run_dpo_vs_simpo_experiment,
    run_grpo_quant_ref_experiment,
)


def _find_lean_binary() -> str | None:
    elan_lean = Path.home() / ".elan" / "bin" / "lean"
    if elan_lean.exists() and os.access(elan_lean, os.X_OK):
        return str(elan_lean)
    return shutil.which("lean")


def check_hbm_memory_and_batch_feasibility() -> None:
    """Gate 1: Verify exact 70B HBM breakdown and batch-size feasibility on 16x H100-80GB."""
    cfg = ModelHardwareConfig()
    bf16 = compute_memory_breakdown("bf16_ref", cfg)
    w4 = compute_memory_breakdown("grpo_w4a16_ref", cfg)
    cache = compute_memory_breakdown("dpo_logprob_cache", cfg)

    assert abs(bf16["ref_total_gb_cluster"] - 140.0) < 1e-6
    assert abs(w4["ref_total_gb_cluster"] - 36.09375) < 1e-5
    assert cache["ref_total_gb_cluster"] == 0.0
    assert w4["ref_hbm_savings_x"] > 3.87

    assert bf16["max_micro_batch"] == 0.0, f"Expected BF16 OOM (B_max=0), got {bf16['max_micro_batch']}"
    assert w4["max_micro_batch"] == 5.0
    assert cache["max_micro_batch"] == 6.0
    assert abs(cache["act_headroom_gb_per_gpu"] / bf16["act_headroom_gb_per_gpu"] - 8.0) < 1e-6

    print(
        f"[PASS] Gate 1: 70B HBM (16x H100-80GB) — BF16 ref 140.00 GB (B_max=0 OOM) vs "
        f"W4A16 36.09 GB ({w4['ref_hbm_savings_x']:.2f}x smaller, B_max=5) vs "
        f"Offline LogProbCache 0.00 GB (8.0x headroom, B_max=6)"
    )


def check_dpo_cache_and_simpo_graveyard() -> None:
    """Gate 2: Verify DPO Offline FP16 LogProbCache parity & Graveyard 1 (SimPO KL-drift collapse)."""
    res = run_dpo_vs_simpo_experiment(seed=42)
    assert res["cache_max_abs_err"] < 0.01, f"FP16 cache error too large: {res['cache_max_abs_err']}"
    assert res["dpo_param_parity_l2"] < 1e-4, f"DPO param parity too high: {res['dpo_param_parity_l2']}"
    assert res["dpo_cache_win_rate"] == res["dpo_bf16_win_rate"]

    sweep = {r["beta"]: r for r in res["simpo_sweep"]}
    r_05 = sweep[0.5]
    r_40 = sweep[4.0]
    assert r_05["simpo_kl"] > 3.0 and r_05["simpo_len_ratio"] > 1.90
    assert r_40["simpo_kl"] > 6.0 and r_40["simpo_len_ratio"] > 2.30
    assert r_40["dpo_cache_kl"] < 0.30 and r_40["simpo_kl"] / r_40["dpo_cache_kl"] > 25.0

    print(
        f"[PASS] Gate 2: DPO Offline FP16 Cache parity={res['dpo_param_parity_l2']:.2e} "
        f"(win_rate={res['dpo_cache_win_rate']:.4f}) & Graveyard 1 (SimPO): "
        f"at beta=4.0 SimPO KL={r_40['simpo_kl']:.2f} (len={r_40['simpo_len_ratio']:.2f}x) vs "
        f"DPO-Cache KL={r_40['dpo_cache_kl']:.2f} (len={r_40['dpo_cache_len_ratio']:.2f}x)"
    )


def check_pcie5_offload_graveyard() -> None:
    """Gate 3: Verify Graveyard 2 (un-pipelined CPU offload PCIe5 stall) & Cache 1.33x speedup."""
    rows = sweep_pcie5_cpu_offload_stall()
    r_512 = rows[0]
    r_1024 = rows[1]
    assert abs(r_512["cache_speedup_vs_bf16"] - (4.0 / 3.0)) < 1e-3
    assert r_512["cpu_slowdown_vs_w4"] > 2.90 and r_512["cpu_gpu_util"] < 0.35
    assert r_1024["cpu_slowdown_vs_w4"] > 1.95 and r_1024["cpu_gpu_util"] < 0.50

    print(
        f"[PASS] Gate 3: Graveyard 2 (PCIe5 CPU offload stall) — at 512 toks/GPU, "
        f"CPU offload {r_512['cpu_offload_ms']:.1f}ms ({r_512['cpu_slowdown_vs_w4']:.2f}x slower than W4A16, "
        f"util={r_512['cpu_gpu_util']*100:.1f}%); Offline Cache achieves exact {r_512['cache_speedup_vs_bf16']:.2f}x speedup"
    )


def check_grpo_w4a16_vs_int2_graveyard() -> None:
    """Gate 4: Verify GRPO W4A16+KL-Guard fidelity & Graveyard 3 (Naive INT2 ref collapse)."""
    res = run_grpo_quant_ref_experiment(seed=77)
    assert res["int2_token_lp_mae"] > 0.90
    assert res["w4_token_lp_mae"] < 0.25
    assert res["int2_token_lp_mae"] / res["w4_token_lp_mae"] > 4.5
    assert res["int2_sign_flip_rate"] > 0.15
    assert res["w4_sign_flip_rate"] < 0.08
    assert res["kl_noise_int2"] / res["kl_noise_w4_guard"] > 25.0
    assert res["w4_theta_rel_l2"] < 0.005
    assert res["int2_theta_rel_l2"] / res["w4_theta_rel_l2"] > 30.0

    print(
        f"[PASS] Gate 4: GRPO W4A16+KL-Guard vs Graveyard 3 (Naive INT2) — "
        f"MAE {res['w4_token_lp_mae']:.4f} vs {res['int2_token_lp_mae']:.4f} "
        f"({res['int2_token_lp_mae']/res['w4_token_lp_mae']:.1f}x), "
        f"sign-flip {res['w4_sign_flip_rate']*100:.2f}% vs {res['int2_sign_flip_rate']*100:.2f}%, "
        f"KL noise {res['kl_noise_w4_guard']:.4f} vs {res['kl_noise_int2']:.4f} "
        f"({res['kl_noise_int2']/res['kl_noise_w4_guard']:.1f}x), "
        f"theta_rel_l2 {res['w4_theta_rel_l2']:.4f} vs {res['int2_theta_rel_l2']:.4f} "
        f"({res['int2_theta_rel_l2']/res['w4_theta_rel_l2']:.1f}x)"
    )


def check_lean_proofs_and_schema() -> None:
    """Gate 5: Verify Lean 4 proofs (0 sorry, 0 axioms, 0 Mathlib) and canonical claim.json schema."""
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), "Missing proofs.lean"
    src = proofs_path.read_text(encoding="utf-8")
    code_lines = [ln for ln in src.splitlines() if not ln.strip().startswith("--")]
    code_body = "\n".join(code_lines)
    while "/-" in code_body and "-/" in code_body:
        s_idx = code_body.index("/-")
        e_idx = code_body.index("-/", s_idx + 2) + 2
        code_body = code_body[:s_idx] + code_body[e_idx:]

    assert "import Mathlib" not in code_body, "Forbidden import Mathlib found in proofs.lean"
    assert "sorry" not in code_body, "Forbidden `sorry` found in proofs.lean"
    assert "\naxiom " not in ("\n" + code_body), "Forbidden custom `axiom` found in proofs.lean"
    theorem_count = code_body.count("theorem ")
    assert theorem_count >= 6, f"Expected >=6 theorems in proofs.lean, found {theorem_count}"

    lean_bin = _find_lean_binary()
    assert lean_bin is not None, "Lean 4 binary not found ($HOME/.elan/bin/lean or PATH)"
    proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"

    claim_path = LAB_DIR / "claim.json"
    assert claim_path.exists(), "Missing claim.json"
    claim = json.loads(claim_path.read_text(encoding="utf-8"))
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "dpo-grpo-memory-ref-free"
    not_promising = [c for c in claim["claims"] if c["verdict"] == "NOT_PROMISING"]
    assert len(not_promising) >= 3, f"Expected >=3 NOT_PROMISING claims, found {len(not_promising)}"

    print(
        f"[PASS] Gate 5: Lean 4 verified ({theorem_count} pure Init theorems, 0 sorry, 0 axioms) "
        f"& claim.json v1 valid ({len(claim['claims'])} claims, {len(not_promising)} NOT_PROMISING)"
    )


def main() -> int:
    t0 = time.perf_counter()
    print("=== Verifying dpo-grpo-memory-ref-free (Wave 19) ===")
    check_hbm_memory_and_batch_feasibility()
    check_dpo_cache_and_simpo_graveyard()
    check_pcie5_offload_graveyard()
    check_grpo_w4a16_vs_int2_graveyard()
    check_lean_proofs_and_schema()
    elapsed = time.perf_counter() - t0
    assert elapsed < 20.0, f"Verification exceeded 20s CPU budget: {elapsed:.2f}s"
    print(f"=== ALL GATES PASSED in {elapsed:.2f}s (<20s CPU budget) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
