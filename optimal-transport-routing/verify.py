"""
Deterministic Verification Contract for `optimal-transport-routing/`.

Runs in <15s on CPU, verifies all quantitative claims, exactness invariants,
adversarial falsifications, distributed roofline bounds, and machine-checked
Lean 4 proofs (`proofs.lean`), exiting 0 on PASS.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import numpy as np

# Ensure local imports work regardless of CWD
LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from routers import (
    AuxLossFreeRouter,
    DMSinkhornRouter,
    EntropyAdaptiveSinkhornRouter,
    ExpertChoiceRouter,
    LinearSinkhornRouter,
    LogSinkhornRouter,
    TopKAuxLossRouter,
    generate_zipf_logits,
    log_sinkhorn_solve,
    _topk_indices,
)
from benchmarks import run_all_benchmarks


def check(name: str, condition: bool, detail: str) -> None:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}: {detail}")
    if not condition:
        raise AssertionError(f"Verification failed: {name} ({detail})")


def main() -> None:
    t0 = time.perf_counter()
    print("=== Optimal-Transport MoE Routing Verification Suite ===\n")

    # 1. Exact Dual-Potential Equivalence Parity (Theorem 2: 0 mismatches)
    rng = np.random.default_rng(42)
    S_eq = generate_zipf_logits(rng, B=256, E=64, zipf_s=1.2, logit_scale=2.0, domain_bias_strength=1.6)
    u, v, P, col_err = log_sinkhorn_solve(S_eq, eps=0.5, k=4, n_iters=50)
    idx_P = _topk_indices(P, k=4)
    idx_bias = _topk_indices(S_eq + 0.5 * v[None, :], k=4)
    mismatches = int(np.sum(idx_P != idx_bias))
    max_row_err = float(np.max(np.abs(P.sum(axis=1) - 4.0)))
    check(
        "C0_DualPotentialEquivalence",
        mismatches == 0 and col_err < 1e-12 and max_row_err < 1e-4,
        f"top-k mismatches={mismatches}, col_L1_err={col_err:.2e}, max_row_err={max_row_err:.2e}",
    )

    # 2. Run full deterministic benchmark suite (generates results.json)
    res = run_all_benchmarks(save_json=True)

    # 3. Verify Benchmark 1: DM-Sinkhorn-MoE (T=1, 2) matches/beats Cold T=20 with 10x-20x fewer iters
    b1 = {m["name"]: m for m in res["benchmark_1_zipf_pareto"]["methods"]}
    cold20 = b1["Cold Log-Sinkhorn (T=20, eps=0.5)"]
    dm1 = b1["DM-Sinkhorn-MoE (Novel, T=1, eps=0.5)"]
    dm2 = b1["DM-Sinkhorn-MoE (Novel, T=2, eps=0.5)"]
    ea5 = b1["EA-LogSinkhorn (Novel, T=5, tau=0.25)"]
    unbal = b1["Unconstrained Top-k (alpha=0)"]
    aux1 = b1["Top-k + AuxLoss (alpha=1.0)"]
    ec = b1["Expert-Choice (C=1.0)"]
    alf_osc = b1["Aux-Loss-Free (gamma=1.0)"]

    check(
        "C1_DMSinkhorn_ZipfPareto",
        dm1["imbalance"] <= cold20["imbalance"] + 0.05
        and dm2["imbalance"] <= cold20["imbalance"] + 0.05
        and dm1["token_drop_rate"] == 0.0
        and dm1["grad_cosine_conflict"] == 0.0
        and unbal["imbalance"] > 10.0,
        f"Unbal={unbal['imbalance']}x, Cold20={cold20['imbalance']}x, DM-T1={dm1['imbalance']}x, DM-T2={dm2['imbalance']}x, EA-T5={ea5['imbalance']}x",
    )

    check(
        "C2_AuxLossConflict_ExpertChoiceDrops_ALFOscillation",
        aux1["grad_cosine_conflict"] < -0.90
        and ec["imbalance"] == 1.0
        and ec["token_drop_rate"] > 0.02
        and alf_osc["load_swing_l1"] > 0.70,
        f"AuxLoss(1.0) cos={aux1['grad_cosine_conflict']}, EC drop={ec['token_drop_rate']*100:.2f}%, ALF(1.0) swing={alf_osc['load_swing_l1']}",
    )

    # 4. Verify Benchmark 2: Sudden Domain Shift (Code -> Math -> Multilingual)
    b2 = {m["name"]: m for m in res["benchmark_2_domain_shift"]["methods"]}
    b2_dm2 = b2["DM-Sinkhorn-MoE (Novel, T=2)"]
    b2_cold2 = b2["Cold Log-Sinkhorn (T=2)"]
    b2_alf02 = b2["Aux-Loss-Free (gamma=0.02)"]
    b2_alf80 = b2["Aux-Loss-Free (gamma=0.80, oscillating)"]

    check(
        "C3_DomainShift_FastRecovery",
        b2_dm2["mean_imbalance"] < 1.75
        and b2_dm2["mean_imbalance"] < 0.5 * b2_cold2["mean_imbalance"]
        and b2_dm2["mean_imbalance"] < 0.5 * b2_alf80["mean_imbalance"]
        and b2_dm2["shift1_recovery_steps"] <= 5
        and b2_alf02["shift1_recovery_steps"] == 20,
        f"DM-T2 mean={b2_dm2['mean_imbalance']}x (rec={b2_dm2['shift1_recovery_steps']},{b2_dm2['shift2_recovery_steps']}), Cold-T2={b2_cold2['mean_imbalance']}x, ALF(0.02)={b2_alf02['mean_imbalance']}x",
    )

    # 5. Verify Benchmark 3: Causal Leakage & B=1 Single-Token Decode
    b3 = res["benchmark_3_causality_and_decode"]
    leak = b3["causal_leakage_rates"]
    stream = {m["name"]: m for m in b3["b1_decode_stream"]}
    dm_b1 = stream["DM-Sinkhorn-MoE (B=1, causal decode)"]
    cold_b1 = stream["Cold Log-Sinkhorn (B=1, T=10)"]
    ec_b1 = stream["Expert-Choice (B=1, C=1.0)"]
    topk_b1 = stream["Unconstrained Top-k (B=1)"]

    check(
        "C4_Causality_And_B1Decode",
        leak["Cold Log-Sinkhorn (T=10, batch)"] > 0.20
        and leak["Expert-Choice (C=1.0, batch)"] > 0.20
        and leak["DM-Sinkhorn-MoE (causal decode mode)"] == 0.0
        and b3["b1_cold_sinkhorn_plan_spread"] < 1e-14
        and ec_b1["slots_per_token"] == 32.0
        and dm_b1["slots_per_token"] == 2.0
        and dm_b1["sinkhorn_iters_per_token"] == 0.0
        and dm_b1["stream_imbalance"] < 1.60
        and dm_b1["stream_affinity_retention"] > 2.5 * cold_b1["stream_affinity_retention"],
        f"Leak(Cold={leak['Cold Log-Sinkhorn (T=10, batch)']*100:.1f}%, EC={leak['Expert-Choice (C=1.0, batch)']*100:.1f}%, DM=0.0%), B=1 spread={b3['b1_cold_sinkhorn_plan_spread']:.2e}, DM_B1 imb={dm_b1['stream_imbalance']}x aff={dm_b1['stream_affinity_retention']}",
    )

    # 6. Verify Benchmark 4: Small-Epsilon Underflow & Scale Invariance
    b4 = res["benchmark_4_numerical_stability"]
    eps_map = {r["eps"]: r for r in b4["eps_sweep"]}
    scale_map = {r["logit_scale"]: r for r in b4["scale_sweep"]}

    check(
        "C5_NumericalStability_And_ScaleInvariance",
        eps_map[0.1]["linear_fp32_nan"] is True
        and eps_map[0.05]["linear_fp32_nan"] is True
        and all(not r["log_domain_nan"] for r in b4["eps_sweep"])
        and scale_map[50.0]["fixed_eps_imbalance"] > 8.0
        and scale_map[50.0]["ea_imbalance"] == scale_map[0.05]["ea_imbalance"]
        and scale_map[50.0]["ea_imbalance"] < 2.0,
        f"LinFP32 NaN at eps<=0.10, LogDomain 0 NaNs to eps=0.001; scale=50x Fixed={scale_map[50.0]['fixed_eps_imbalance']}x vs EA={scale_map[50.0]['ea_imbalance']}x",
    )

    # 7. Verify Benchmark 5: Distributed All-Reduce Roofline (H100 & B200, EP=8, 32, 64)
    b5 = res["benchmark_5_distributed_roofline"]["layer_roofline"]
    h100_ep64_b64 = next(r for r in b5 if "H100" in r["hardware"] and r["ep"] == 64 and r["b_local"] == 64)
    b200_ep64_b64 = next(r for r in b5 if "B200" in r["hardware"] and r["ep"] == 64 and r["b_local"] == 64)
    h100_ep64_b256 = next(r for r in b5 if "H100" in r["hardware"] and r["ep"] == 64 and r["b_local"] == 256)

    check(
        "C6_DistributedRoofline_RDMAWall",
        h100_ep64_b64["cold20_sync_share_pct"] > 90.0
        and b200_ep64_b64["cold20_sync_share_pct"] > 92.0
        and h100_ep64_b64["dm2_speedup_vs_cold20"] > 5.0
        and b200_ep64_b64["dm2_speedup_vs_cold20"] > 6.0
        and h100_ep64_b256["dm2_speedup_vs_unbalanced"] > 1.5
        and h100_ep64_b256["t_max_beneficial_iters"] < 20.0,
        f"H100 EP64 B=64 Cold20 sync={h100_ep64_b64['cold20_sync_share_pct']}%, DM2 speedup={h100_ep64_b64['dm2_speedup_vs_cold20']}x; B200 DM2 speedup={b200_ep64_b64['dm2_speedup_vs_cold20']}x",
    )

    # 8. Verify Machine-Checked Lean 4 Proofs (zero sorry, zero custom axioms)
    lean_path = os.path.join(LAB_DIR, "proofs.lean")
    with open(lean_path, "r", encoding="utf-8") as f:
        lean_src = f.read()
    has_sorry = "sorry" in lean_src.split("namespace OptimalTransportRouting", 1)[1]
    has_axiom = "axiom " in lean_src.split("namespace OptimalTransportRouting", 1)[1]
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proc = subprocess.run([lean_bin, lean_path], capture_output=True, text=True, check=False)
    check(
        "C7_Lean4_MachineCheckedProofs",
        proc.returncode == 0 and not has_sorry and not has_axiom,
        f"lean exit={proc.returncode}, sorry={has_sorry}, custom_axiom={has_axiom}",
    )

    elapsed = time.perf_counter() - t0
    print(f"\nALL 8 VERIFICATION CHECKS PASSED in {elapsed:.2f}s.")


if __name__ == "__main__":
    main()
