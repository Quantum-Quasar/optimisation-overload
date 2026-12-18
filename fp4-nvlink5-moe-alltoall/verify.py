"""
verify.py — Deterministic, self-contained verification contract for
`fp4-nvlink5-moe-alltoall/` (Wave 17, Extension Loop 3/5).

Exits 0 on PASS, non-zero on FAIL. Zero fragile wall-clock timing assertions.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys

import numpy as np

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LAB_DIR)

from fabric_sim import (
    DEFAULT_FABRIC,
    generate_zipf_routing,
    simulate_method,
    theoretical_crossover_bytes,
)
from moe_numerical import (
    run_moe_numerical_suite,
    verify_rail_aligned_precombine_associativity,
)
from quantizers import (
    BYTES_BF16,
    BYTES_NVFP4_BLK16,
    block_fwht,
    block_ifwht,
    get_hadamard_matrix,
)


def check_1_fwht_orthonormality() -> str:
    h32 = get_hadamard_matrix(32)
    orth_err = float(np.max(np.abs(h32 @ h32.T - np.eye(32))))
    rng = np.random.default_rng(20261218)
    x = rng.standard_normal((64, 256))
    rt_err = float(np.max(np.abs(block_ifwht(block_fwht(x, 32), 32) - x)))
    assert orth_err < 1e-13, f"H32 orthonormality failed: {orth_err}"
    assert rt_err < 1e-13, f"Block-32 FWHT round-trip failed: {rt_err}"
    return f"orth_err={orth_err:.2e}, rt_err={rt_err:.2e}"


def check_2_precombine_associativity() -> str:
    err = verify_rail_aligned_precombine_associativity()
    assert err < 1e-13, f"Rail-aligned pre-combine associativity failed: {err}"
    return f"max_abs_err={err:.2e} (< 1e-13)"


def check_3_asymmetric_snr_and_d1_falsification() -> str:
    res = run_moe_numerical_suite()
    d1 = res["Naive-FP4-Sym-Combine (Dead End D1, blk64)"]
    d1_blk16 = res["Naive-NVFP4-Sym-Combine (blk16 unrotated)"]
    rev = res["Reversed-Asym (BF16-Disp + FP4-blk64-Comb)"]
    fused = res["NVL72-FusedHad-A2A (Had-NVFP4 + FP8/BF16-Out)"]
    ultra = res["NVFP4-Had + BF16-Combine (Ultra-High Prec)"]

    # Traffic reduction > 2.48x
    assert fused["traffic_reduction_vs_bf16"] > 2.48, fused["traffic_reduction_vs_bf16"]
    # Combine-only BulkSNR separation > 20 dB over D1 blk64 and > 15 dB over blk16 unrotated
    comb_gain_d1 = fused["combine_only_bulk_snr_db"] - d1["combine_only_bulk_snr_db"]
    comb_gain_blk16 = fused["combine_only_bulk_snr_db"] - d1_blk16["combine_only_bulk_snr_db"]
    assert comb_gain_d1 > 20.0, f"Combine gain over D1 too small: {comb_gain_d1:.2f} dB"
    assert comb_gain_blk16 > 15.0, f"Combine gain over blk16 too small: {comb_gain_blk16:.2f} dB"
    # End-to-end BulkSNR beats D1 and Reversed-Asym, and is within 0.25 dB of BF16 combine
    assert fused["bulk_snr_db"] - d1["bulk_snr_db"] > 7.0
    assert fused["bulk_snr_db"] - rev["bulk_snr_db"] > 6.0
    assert abs(ultra["bulk_snr_db"] - fused["bulk_snr_db"]) < 0.25
    # D1 genuinely collapses below 11 dB Combine BulkSNR
    assert d1["combine_only_bulk_snr_db"] < 11.5
    return (
        f"cut={fused['traffic_reduction_vs_bf16']:.2f}x, "
        f"CmbBulk={fused['combine_only_bulk_snr_db']:.2f}dB vs D1={d1['combine_only_bulk_snr_db']:.2f}dB "
        f"(+{comb_gain_d1:.2f}dB), E2E-Bulk={fused['bulk_snr_db']:.2f}dB vs Rev={rev['bulk_snr_db']:.2f}dB"
    )


def check_4_crossover_and_d2_tiny_packet_slowdown() -> str:
    spec = DEFAULT_FABRIC
    m_sw = theoretical_crossover_bytes(
        spec.delta_codec_sw_us, BYTES_BF16, BYTES_NVFP4_BLK16, spec.eff_nvl5_gbps
    )
    m_fused = theoretical_crossover_bytes(
        spec.delta_codec_fused_us, BYTES_BF16, BYTES_NVFP4_BLK16, spec.eff_nvl5_gbps
    )
    assert m_sw > 12.0e6 and m_fused < 1.1e6
    assert m_sw / m_fused > 12.0

    # Dead End D2: B in {1, 2, 4} strictly slower under SW-Had-NVFP4-A2A than Flat-BF16-A2A
    sw_ratios = []
    for b in [1, 2, 4]:
        wl = generate_zipf_routing(ep=72, batch_tokens_per_gpu=b, top_k=8, zipf_s=1.2)
        r_bf16 = simulate_method("Flat-BF16-A2A", wl, spec)
        r_sw = simulate_method("SW-Had-NVFP4-A2A", wl, spec)
        r_fused = simulate_method("NVL72-FusedHad-A2A", wl, spec)
        assert r_sw.total_us > r_bf16.total_us, f"D2 should be slower at B={b}"
        assert not r_fused.codec_active, f"Gate should be OFF at B={b}"
        assert r_fused.total_us <= r_bf16.total_us, f"Gated fused regressed at B={b}"
        sw_ratios.append(r_bf16.total_us / r_sw.total_us)

    # Above crossover (B=256): Gate turns ON and delivers > 3.0x speedup on NVL72
    wl256 = generate_zipf_routing(ep=72, batch_tokens_per_gpu=256, top_k=8, zipf_s=1.2)
    r_bf16_256 = simulate_method("Flat-BF16-A2A", wl256, spec)
    r_fused_256 = simulate_method("NVL72-FusedHad-A2A", wl256, spec)
    assert r_fused_256.codec_active
    spd_256 = r_bf16_256.total_us / r_fused_256.total_us
    assert spd_256 > 3.0, f"Expected >3.0x at EP=72 B=256, got {spd_256:.2f}x"

    return (
        f"M*_sw={m_sw/1e6:.2f}MB, M*_fused={m_fused/1e6:.3f}MB, "
        f"D2 B=1..4 speedup={min(sw_ratios):.2f}x..{max(sw_ratios):.2f}x (slowdown), "
        f"NVL72-Fused B=256={spd_256:.2f}x"
    )


def check_5_cross_rack_rail_aligned_and_d3_falsification() -> str:
    spec = DEFAULT_FABRIC
    summary = []
    for ep in [144, 256]:
        wl = generate_zipf_routing(ep=ep, batch_tokens_per_gpu=256, top_k=8, zipf_s=1.2)
        r_bf16 = simulate_method("Flat-BF16-A2A", wl, spec)
        r_flat_fp4 = simulate_method("Flat-NVFP4-CrossRack", wl, spec)
        r_rail = simulate_method("RailAlign-NVL72-HierA2A", wl, spec)

        ib_cut = r_flat_fp4.ib_bytes_per_gpu / r_rail.ib_bytes_per_gpu
        spd_bf16 = r_bf16.total_us / r_rail.total_us
        spd_flat = r_flat_fp4.total_us / r_rail.total_us

        assert ib_cut > 2.0, f"EP={ep} IB cut too small: {ib_cut:.2f}x"
        assert spd_bf16 > 10.0, f"EP={ep} speedup vs BF16 too small: {spd_bf16:.2f}x"
        assert spd_flat > 5.0, f"EP={ep} speedup vs Flat-NVFP4 too small: {spd_flat:.2f}x"
        summary.append(
            f"EP={ep}: IB_cut={ib_cut:.2f}x, {spd_bf16:.2f}x vs BF16, {spd_flat:.2f}x vs FlatFP4"
        )
    return "; ".join(summary)


def check_6_ungated_nvls_top2_d4_falsification() -> str:
    spec = DEFAULT_FABRIC
    slowdowns = []
    for ep in [8, 32, 72]:
        wl = generate_zipf_routing(ep=ep, batch_tokens_per_gpu=256, top_k=2, zipf_s=1.2)
        r_ung = simulate_method("Ungated-NVLS-Top2", wl, spec)
        r_gat = simulate_method("NVL72-FusedHad-A2A", wl, spec)
        assert r_ung.multicast_waste_frac >= 0.75, f"Expected >=75% waste, got {r_ung.multicast_waste_frac}"
        assert not r_gat.multicast_active, "Density gate should disable multicast on top-2"
        slow = r_ung.total_us / r_gat.total_us
        assert slow > 2.0, f"Expected >2.0x slowdown from ungated NVLS top-2, got {slow:.2f}x"
        slowdowns.append(slow)
    return f"RX_waste=75.0%, slowdown={min(slowdowns):.2f}x..{max(slowdowns):.2f}x across EP=8..72"


def check_7_lean4_proofs() -> str:
    lean_file = os.path.join(LAB_DIR, "proofs.lean")
    assert os.path.exists(lean_file), "proofs.lean missing"
    with open(lean_file, "r", encoding="utf-8") as f:
        src = f.read()

    # Strip comments before scanning for forbidden keywords
    no_block_comments = re.sub(r"/-.*?-/", "", src, flags=re.S)
    no_comments = re.sub(r"--[^\n]*", "", no_block_comments)
    assert not re.search(r"\bsorry\b", no_comments), "proofs.lean contains sorry!"
    assert not re.search(r"\baxiom\b", no_comments), "proofs.lean contains custom axiom!"
    assert not re.search(r"\bimport\s+Mathlib\b", no_comments), "proofs.lean imports Mathlib!"

    thm_count = len(re.findall(r"\btheorem\s+\w+", no_comments))
    assert thm_count >= 8, f"Expected >= 8 theorems in proofs.lean, found {thm_count}"

    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if os.path.exists("/usr/bin/lean") else None)
    assert lean_bin is not None, "lean binary not found on PATH or /usr/bin/lean"
    proc = subprocess.run([lean_bin, lean_file], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return f"{thm_count} theorems verified (0 sorry, 0 custom axioms, exit 0)"


def main() -> None:
    checks = [
        ("C1_FWHT_Orthonormality", check_1_fwht_orthonormality),
        ("C2_PreCombine_Associativity", check_2_precombine_associativity),
        ("C3_Asym_SNR_and_D1_Falsification", check_3_asymmetric_snr_and_d1_falsification),
        ("C4_Crossover_Mstar_and_D2_Slowdown", check_4_crossover_and_d2_tiny_packet_slowdown),
        ("C5_CrossRack_RailAlign_and_D3_Wall", check_5_cross_rack_rail_aligned_and_d3_falsification),
        ("C6_Ungated_NVLS_Top2_D4_Waste", check_6_ungated_nvls_top2_d4_falsification),
        ("C7_Lean4_Core_Proofs", check_7_lean4_proofs),
    ]
    print("Running fp4-nvlink5-moe-alltoall verification contract...")
    for name, fn in checks:
        detail = fn()
        print(f"  [PASS] {name}: {detail}")
    print(f"ALL {len(checks)}/{len(checks)} CHECKS PASSED.")


if __name__ == "__main__":
    main()
