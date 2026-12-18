"""Deterministic verification entrypoint for `memory-centric-pim-hbm4-sim/`.

Checks all headline claims, numerical parity gates, thermal TDP invariants,
exact B*(L) / L*(B) crossovers, all 4 falsified dead ends, and Lean 4.36.0 proofs.
No fragile wall-clock assertions. Exits 0 on PASS.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

# Ensure local imports work regardless of working directory
LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from algorithms import evaluate_policy
from hardware import RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT
from models import DEEPSEEK_671B_MOE, LLAMA3_70B_DENSE
from simulator import run_full_benchmark


def verify_lean_proofs() -> None:
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    if not os.path.exists(lean_bin):
        raise RuntimeError("Lean 4 binary not found; cannot verify proofs.lean")
    proofs_path = os.path.join(LAB_DIR, "proofs.lean")
    with open(proofs_path, "r", encoding="utf-8") as f:
        src = f.read()
    # Guard against sorry or custom axioms
    for line in src.splitlines():
        stripped = line.strip()
        if stripped.startswith("--") or stripped.startswith("/-"):
            continue
        assert "sorry" not in stripped.split(), f"Found sorry in proofs.lean: {line}"
        assert not stripped.startswith("axiom "), f"Found custom axiom in proofs.lean: {line}"
    proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}")
    print("[PASS] Lean 4.36.0 core proofs verified (0 sorry, 0 custom axioms)")


def main() -> int:
    res = run_full_benchmark()

    # 1. Closed-form crossovers & thermal cap checks
    cf = res["closed_form"]
    assert abs(cf["I_star_fp16"] - 16.0) < 1e-9
    assert abs(cf["B_star_dense_fp16"] - 16.0) < 1e-9
    assert 4.8 < cf["B_star_dense_int4"] < 5.0
    assert 66.0 < cf["thermal_bw_cap_ai1_tbps"] < 67.0
    assert abs(cf["thermal_bw_cap_ai8_tbps"] - 32.0) < 1e-9
    print(
        f"[PASS] Closed-form crossovers: I*_fp16={cf['I_star_fp16']:.2f}, "
        f"B*_dense_fp16={cf['B_star_dense_fp16']:.2f}, B*_dense_int4={cf['B_star_dense_int4']:.2f}"
    )

    # 2. Empirical B*(L) & L*(B) crossovers
    bc = res["batch_crossovers_pure_pim_vs_rubin"]
    assert bc["70b_dense_fp16_L1024"] == 18
    assert bc["70b_dense_int4_L1024"] == 7
    assert bc["671b_moe_fp16_L1024"] == 299
    assert bc["671b_moe_int4_L1024"] == 89
    assert bc["671b_moe_fp16_L1024"] > 10 * bc["70b_dense_fp16_L1024"]

    cc = res["context_crossovers_pure_pim_vs_rubin"]
    assert cc["70b_dense_fp16_B24"] == 15024
    assert cc["70b_dense_fp16_B32"] == 24338
    assert cc["70b_dense_fp16_B48"] == 33653
    assert cc["70b_dense_fp16_B24"] < cc["70b_dense_fp16_B32"] < cc["70b_dense_fp16_B48"]
    print(
        f"[PASS] Empirical crossovers: 70B FP16 B*(1K)={bc['70b_dense_fp16_L1024']}, "
        f"671B-MoE FP16 B*(1K)={bc['671b_moe_fp16_L1024']}, "
        f"70B L*(32)={cc['70b_dense_fp16_B32']}"
    )

    # 3. Hybrid dominance & strict thermal TDP invariance across every grid point
    for row in res["grid"]:
        g = row["pure_gpu"]
        p = row["pure_pim_gated"]
        h = row["roofline_dispatch_pim"]
        assert h.tpot_ms <= g.tpot_ms + 1e-9, f"Hybrid slower than GPU on {row['model']} B={row['B']}"
        assert h.tpot_ms <= p.tpot_ms + 1e-9, f"Hybrid slower than Pure-PIM on {row['model']} B={row['B']}"
        assert not h.thermal_violation, f"Thermal TDP violation on {row['model']} B={row['B']}"
        assert h.max_stack_power_w <= RUBIN_HBM4_PIM_DEFAULT.tdp_per_stack_watts + 1e-6
        assert h.max_junction_temp_c <= 85.0 + 1e-6
    print("[PASS] RooflineDispatch-HBM4-PIM dominates Pure-GPU & Pure-PIM with 0 thermal violations (Tj <= 85.0C)")

    # 4. Headline speedups & energy savings
    r70_b1_gpu = evaluate_policy("pure_gpu", LLAMA3_70B_DENSE, 1, 8192, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT, "fp16")
    r70_b1_hyb = evaluate_policy("roofline_dispatch_pim", LLAMA3_70B_DENSE, 1, 8192, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT, "fp16")
    assert r70_b1_gpu.tpot_ms / r70_b1_hyb.tpot_ms > 3.8
    assert r70_b1_gpu.energy_mj_per_token / r70_b1_hyb.energy_mj_per_token > 9.5

    r70_b64_gpu = evaluate_policy("pure_gpu", LLAMA3_70B_DENSE, 64, 131072, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT, "fp16")
    r70_b64_hyb = evaluate_policy("roofline_dispatch_pim", LLAMA3_70B_DENSE, 64, 131072, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT, "fp16")
    r70_b64_pim = evaluate_policy("pure_pim_gated", LLAMA3_70B_DENSE, 64, 131072, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT, "fp16")
    assert r70_b64_hyb.tpot_ms < r70_b64_pim.tpot_ms < r70_b64_gpu.tpot_ms
    assert r70_b64_gpu.tpot_ms / r70_b64_hyb.tpot_ms > 1.85

    rmoe_b32_gpu = evaluate_policy("pure_gpu", DEEPSEEK_671B_MOE, 32, 1024, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT, "fp16")
    rmoe_b32_hyb = evaluate_policy("roofline_dispatch_pim", DEEPSEEK_671B_MOE, 32, 1024, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT, "fp16")
    assert rmoe_b32_gpu.tpot_ms / rmoe_b32_hyb.tpot_ms > 3.3
    assert rmoe_b32_gpu.energy_mj_per_token / rmoe_b32_hyb.energy_mj_per_token > 6.5
    print(
        f"[PASS] Headline gains: 70B B=1 L=8K {r70_b1_gpu.tpot_ms/r70_b1_hyb.tpot_ms:.2f}x "
        f"({r70_b1_gpu.energy_mj_per_token/r70_b1_hyb.energy_mj_per_token:.2f}x energy), "
        f"671B-MoE B=32 L=1K {rmoe_b32_gpu.tpot_ms/rmoe_b32_hyb.tpot_ms:.2f}x"
    )

    # 5. All 4 Dead Ends explicitly falsified
    # Dead End 1: Prefill + Large-Batch B>=32 dense GEMM offload to PIM
    pf = res["prefill_2048"]
    assert pf["pim_slowdown_vs_gpu"] > 13.0
    assert pf["hybrid_pim_ops"] == ()
    r70_b64_1k_gpu = evaluate_policy("pure_gpu", LLAMA3_70B_DENSE, 64, 1024, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT, "int4")
    r70_b64_1k_pim = evaluate_policy("pure_pim_gated", LLAMA3_70B_DENSE, 64, 1024, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT, "int4")
    assert r70_b64_1k_pim.tpot_ms / r70_b64_1k_gpu.tpot_ms > 6.0

    # Dead End 2: Ungated Thermal PIM (PROCHOT collapse)
    r70_b1_ung = evaluate_policy("dead_end_ungated_thermal", LLAMA3_70B_DENSE, 1, 8192, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT, "fp16")
    assert r70_b1_ung.thermal_violation
    assert r70_b1_ung.max_junction_temp_c > 95.0
    assert r70_b1_ung.tpot_ms / r70_b1_hyb.tpot_ms > 2.0

    # Dead End 3: Unaligned Cross-Stack Pin Reduction
    r70_b1_unal = evaluate_policy("dead_end_unaligned_pin", LLAMA3_70B_DENSE, 1, 8192, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT, "fp16")
    assert r70_b1_unal.tpot_ms / r70_b1_hyb.tpot_ms > 2.3
    rmoe_b32_int4_hyb = evaluate_policy("roofline_dispatch_pim", DEEPSEEK_671B_MOE, 32, 1024, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT, "int4")
    rmoe_b32_int4_unal = evaluate_policy("dead_end_unaligned_pin", DEEPSEEK_671B_MOE, 32, 1024, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT, "int4")
    assert rmoe_b32_int4_unal.tpot_ms / rmoe_b32_int4_hyb.tpot_ms > 5.0

    # Dead End 4: Naive FP16 Softmax without online tile-max streaming (NaN + latency blowup)
    np_res = res["numerical_parity"]
    assert np_res["bank_tile_stream_max_abs_err"] < 1e-12
    assert np_res["naive_fp16_has_nan_or_inf"] is True
    assert np_res["pin_traffic_reduction_x"] > 15.0
    assert np_res["int4_dequant_gemv_max_abs_err"] < 1e-13
    r70_b64_ns = evaluate_policy("dead_end_naive_fp16_softmax", LLAMA3_70B_DENSE, 64, 131072, RUBIN_HBM4_GPU, RUBIN_HBM4_PIM_DEFAULT, "fp16")
    assert r70_b64_ns.tpot_ms / r70_b64_hyb.tpot_ms > 1.4
    print(
        f"[PASS] All 4 dead ends falsified: Prefill={pf['pim_slowdown_vs_gpu']:.2f}x slower, "
        f"Ungated={r70_b1_ung.tpot_ms/r70_b1_hyb.tpot_ms:.2f}x slower (Tj={r70_b1_ung.max_junction_temp_c:.1f}C), "
        f"Unaligned={rmoe_b32_int4_unal.tpot_ms/rmoe_b32_int4_hyb.tpot_ms:.2f}x slower, "
        f"NaiveFP16=NaN + {r70_b64_ns.tpot_ms/r70_b64_hyb.tpot_ms:.2f}x slower"
    )
    print(
        f"[PASS] Numerical parity: BankTileStream err={np_res['bank_tile_stream_max_abs_err']:.2e}, "
        f"INT4-dequant err={np_res['int4_dequant_gemv_max_abs_err']:.2e}"
    )

    # 6. Lean 4.36.0 core proofs
    verify_lean_proofs()
    print("\nALL VERIFICATION GATES PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
