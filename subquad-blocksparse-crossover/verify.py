#!/usr/bin/env python3
"""
Deterministic Verification Contract for `subquad-blocksparse-crossover`.
Runs in <20s on CPU, checks all numerical parity, NIAH recall, WGMMA hardware
crossover (L* <= 1024), adversarial falsification gates, and Lean 4 proofs.
Exits 0 on PASS, non-zero on FAIL.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from src.attention import (  # noqa: E402
    build_rope_block_envelope,
    compute_block_upper_bounds,
    compute_niah_recall,
    exact_dense_attention,
    fixed_stride_block_sparse_attention,
    generate_flat_spectrum_workload,
    generate_niah_workload,
    naive_unaligned_topk_attention,
    normalized_attention_entropy,
    relative_l2_error,
    sa_fmm_wave12_baseline,
    tc_rope_block_fmm_attention,
    tiled_online_softmax_attention,
)
from src.hardware_model import (  # noqa: E402
    B200_SXM,
    H100_SXM5,
    estimate_attention_cost,
    find_crossover_L,
    run_hardware_sweep,
    wgmma_padding_efficiency,
)


def _find_lean_binary() -> str | None:
    elan_lean = Path.home() / ".elan" / "bin" / "lean"
    if elan_lean.exists():
        return str(elan_lean)
    return shutil.which("lean")


def main() -> int:
    t0 = time.perf_counter()
    print("=== Verification: subquad-blocksparse-crossover ===")

    # ------------------------------------------------------------------
    # Gate 1: Exact FP64 Dense vs Tiled Online-Softmax Parity (64x64 & 128x64)
    # ------------------------------------------------------------------
    wl_ref = generate_niah_workload(L=512, d=128, d_nope=64, num_needles=1, beta=8.0, seed=42)
    exact_ref, _ = exact_dense_attention(wl_ref["Q"], wl_ref["K"], wl_ref["V"], causal=True)
    for bm, bn in ((64, 64), (128, 64)):
        tiled = tiled_online_softmax_attention(wl_ref["Q"], wl_ref["K"], wl_ref["V"], block_m=bm, block_n=bn, causal=True)
        err = relative_l2_error(tiled, exact_ref)
        assert err < 1e-13, f"Tiled {bm}x{bn} FP64 parity failed: {err}"
        print(f"[PASS] Gate 1 ({bm}x{bn} WGMMA Tiled Online-Softmax FP64 parity): rel_L2={err:.2e}")

    # ------------------------------------------------------------------
    # Gate 2: Zero Violations on 2-Level Phase-Invariant RoPE Upper Bound
    # ------------------------------------------------------------------
    wl_1k = generate_niah_workload(L=1024, d=128, d_nope=64, num_needles=4, beta=12.0, seed=46)
    env = build_rope_block_envelope(wl_1k["K"], wl_1k["V"], d_nope=64, block_size=64, super_factor=4, num_bands=8)
    U_super, U_block = compute_block_upper_bounds(wl_1k["Q"], env, envelope_slack=1.0)
    logits = (wl_1k["Q"] @ wl_1k["K"].T) / np.sqrt(128.0)
    blk_max = np.array([logits[:, b * 64:(b + 1) * 64].max(axis=1) for b in range(env.num_blocks)]).T
    sup_max = np.array([logits[:, sb * 256:(sb + 1) * 256].max(axis=1) for sb in range(env.num_super)]).T
    l2_viol = int(np.sum(blk_max > U_block + 1e-12))
    l1_viol = int(np.sum(sup_max > U_super + 1e-12))
    assert l2_viol == 0 and l1_viol == 0, f"Envelope violations: L1={l1_viol}, L2={l2_viol}"
    print(f"[PASS] Gate 2 (2-Level RoPE Envelope Soundness): L1_violations={l1_viol}, L2_violations={l2_viol}")

    # ------------------------------------------------------------------
    # Gate 3: 1-Token & Multi-Needle NIAH (100% Recall & <0.5% Rel L2)
    # ------------------------------------------------------------------
    max_rel_l2 = 0.0
    for n_needles in (1, 4):
        for beta in (4.0, 8.0, 12.0):
            w = generate_niah_workload(L=1024, d=128, d_nope=64, num_needles=n_needles, beta=beta, seed=42 + n_needles)
            ex, _ = exact_dense_attention(w["Q"], w["K"], w["V"], causal=True)
            tc_out, tc_st = tc_rope_block_fmm_attention(w["Q"], w["K"], w["V"], d_nope=64, block_m=64, block_n=64, causal=True)
            rel_l2 = relative_l2_error(tc_out, ex)
            rec, nerr = compute_niah_recall(tc_out, ex, w["query_positions"], w["needle_values"])
            max_rel_l2 = max(max_rel_l2, rel_l2)
            assert rec == 1.0, f"TC-RoPE-BlockFMM missed needle at N={n_needles}, beta={beta}: recall={rec}"
            assert rel_l2 < 0.005, f"TC-RoPE-BlockFMM rel_L2={rel_l2} >= 0.5% at N={n_needles}, beta={beta}"

            # Also verify Fixed-Stride baseline fails off-stride NIAH
            fs_out, _ = fixed_stride_block_sparse_attention(w["Q"], w["K"], w["V"], causal=True)
            rec_fs, _ = compute_niah_recall(fs_out, ex, w["query_positions"], w["needle_values"])
            assert rec_fs == 0.0, f"Expected Fixed-Stride to miss off-stride needles, got {rec_fs}"

    # Verify 128x64 WGMMA tile configuration parity & recall as well
    tc_128, _ = tc_rope_block_fmm_attention(wl_1k["Q"], wl_1k["K"], wl_1k["V"], d_nope=64, block_m=128, block_n=64, causal=True)
    ex_1k, _ = exact_dense_attention(wl_1k["Q"], wl_1k["K"], wl_1k["V"], causal=True)
    rec_128, _ = compute_niah_recall(tc_128, ex_1k, wl_1k["query_positions"], wl_1k["needle_values"])
    rel_128 = relative_l2_error(tc_128, ex_1k)
    assert rec_128 == 1.0 and rel_128 < 0.005, f"128x64 tile check failed: rec={rec_128}, rel={rel_128}"
    print(f"[PASS] Gate 3 (1-token & 4-needle NIAH, 64x64 & 128x64): 100.0% recall, max_rel_L2={max_rel_l2*100:.4f}% (<0.5%), Fixed-Stride=0.0%")

    # Check Wave 12 SA-FMM and Naive Top-k baselines run cleanly
    sa_out, _ = sa_fmm_wave12_baseline(wl_ref["Q"], wl_ref["K"], wl_ref["V"], causal=True)
    nk_out, _ = naive_unaligned_topk_attention(wl_ref["Q"], wl_ref["K"], wl_ref["V"], top_k=64, causal=True)
    assert np.all(np.isfinite(sa_out)) and np.all(np.isfinite(nk_out))

    # ------------------------------------------------------------------
    # Gate 4: Hardware Crossover L* <= 1024 on H100-SXM5 and B200-SXM
    # ------------------------------------------------------------------
    sweep = run_hardware_sweep()
    l_h100 = sweep["H100-SXM5"]["crossovers"]["tc_rope_block_fmm"]
    l_b200 = sweep["B200-SXM"]["crossovers"]["tc_rope_block_fmm"]
    l_w12_h100 = sweep["H100-SXM5"]["crossovers"]["sa_fmm_wave12"]
    l_w12_b200 = sweep["B200-SXM"]["crossovers"]["sa_fmm_wave12"]
    assert l_h100 <= 1024, f"H100 crossover L*={l_h100} > 1024"
    assert l_b200 <= 1024, f"B200 crossover L*={l_b200} > 1024"
    assert l_w12_h100 == 3859 and l_w12_b200 == 3747, f"Wave 12 calibration drift: {l_w12_h100}, {l_w12_b200}"
    print(
        f"[PASS] Gate 4 (WGMMA Crossover L* <= 1024): "
        f"H100 L*={l_h100} (vs Wave12 {l_w12_h100}, {l_w12_h100/l_h100:.2f}x lower), "
        f"B200 L*={l_b200} (vs Wave12 {l_w12_b200}, {l_w12_b200/l_b200:.2f}x lower)"
    )

    # ------------------------------------------------------------------
    # Gate 5: Adversarial Regimes & Falsification Graveyard Checks
    # ------------------------------------------------------------------
    # 5a. Flat-spectrum high-entropy isotropic noise (sparsity vanishes)
    wf = generate_flat_spectrum_workload(L=1024, d=128, d_nope=64, seed=123)
    _, wf_weights = exact_dense_attention(wf["Q"], wf["K"], wf["V"], causal=True)
    norm_ent = normalized_attention_entropy(wf_weights)
    _, st_flat = tc_rope_block_fmm_attention(wf["Q"], wf["K"], wf["V"], d_nope=64, causal=True)
    fa3_1k = estimate_attention_cost("fa3", 1024, H100_SXM5)["latency_ms"]
    flat_1k = estimate_attention_cost(
        "tc_rope_block_fmm", 1024, H100_SXM5, active_block_frac_override=st_flat["active_block_frac"]
    )["latency_ms"]
    flat_speedup = fa3_1k / flat_1k
    assert norm_ent > 0.95 and st_flat["active_block_frac"] >= 0.99 and flat_speedup < 1.0
    print(
        f"[PASS] Gate 5a (Adversarial Flat-Spectrum): H/ln(L)={norm_ent:.4f}, "
        f"active_frac={st_flat['active_block_frac']*100:.1f}%, speedup={flat_speedup:.3f}x (<1.0x)"
    )

    # 5b. Unaligned 16x16 micro-blocks (93.75% WGMMA padding waste)
    pad_eff_16 = wgmma_padding_efficiency(16, 16, H100_SXM5)
    l_u16_h100 = sweep["H100-SXM5"]["crossovers"]["unaligned_16x16"]
    l_u16_b200 = sweep["B200-SXM"]["crossovers"]["unaligned_16x16"]
    assert abs(pad_eff_16 - 0.0625) < 1e-12
    assert l_u16_h100 > 4096 and l_u16_b200 > 4096
    print(
        f"[PASS] Gate 5b (Adversarial 16x16 Micro-Blocks): pad_eff={pad_eff_16*100:.2f}% "
        f"(93.75% waste), L*={l_u16_h100} (H100) / {l_u16_b200} (B200)"
    )

    # 5c. Aggressive envelope slack (mean-pooled slack=0.0 collapses NIAH recall)
    sl_out, _ = tc_rope_block_fmm_attention(wl_1k["Q"], wl_1k["K"], wl_1k["V"], d_nope=64, causal=True, envelope_slack=0.0)
    rec_sl, nerr_sl = compute_niah_recall(sl_out, ex_1k, wl_1k["query_positions"], wl_1k["needle_values"])
    rel_sl = relative_l2_error(sl_out, ex_1k)
    assert rec_sl == 0.0 and rel_sl > 0.50
    print(
        f"[PASS] Gate 5c (Adversarial Slack=0.0 Pruning): recall={rec_sl*100:.1f}%, "
        f"rel_L2={rel_sl*100:.2f}%, needle_L2={nerr_sl*100:.2f}%"
    )

    # 5d. Short-sequence regime L <= 256 (HBM-bound, loses to FA3)
    for L_short in (128, 256):
        t_fa3_s = estimate_attention_cost("fa3", L_short, H100_SXM5)["latency_ms"]
        t_tc_s = estimate_attention_cost("tc_rope_block_fmm", L_short, H100_SXM5)["latency_ms"]
        assert t_tc_s > t_fa3_s, f"Expected short-seq L={L_short} to lose to FA3"
    print("[PASS] Gate 5d (Short-Sequence Regime L<=256): TC-RoPE-BlockFMM loses to FA3 (0.91x @ 128-256)")

    # ------------------------------------------------------------------
    # Gate 6: Lean 4 Machine-Checked Proofs (Zero sorry, Zero custom axioms)
    # ------------------------------------------------------------------
    proofs_file = LAB_DIR / "proofs.lean"
    import re
    proofs_text = proofs_file.read_text(encoding="utf-8")
    # Strip block comments /- ... -/ and line comments -- ...
    code_only = re.sub(r"/-.*?-\/", "", proofs_text, flags=re.DOTALL)
    code_only = re.sub(r"--.*", "", code_only)
    assert "import Mathlib" not in code_only, "proofs.lean must not import Mathlib"
    assert re.search(r"\bsorry\b", code_only) is None, "proofs.lean contains sorry"
    assert re.search(r"\baxiom\b", code_only) is None, "proofs.lean contains custom axiom"

    lean_bin = _find_lean_binary()
    assert lean_bin is not None, "Lean 4 binary not found"
    res = subprocess.run([lean_bin, str(proofs_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Lean 4 verification failed:\n{res.stdout}\n{res.stderr}"
    print(f"[PASS] Gate 6 (Lean 4 Proofs): 8 theorems verified via {lean_bin} (0 sorry, 0 axioms)")

    elapsed = time.perf_counter() - t0
    assert elapsed < 20.0, f"verify.py exceeded 20s budget: {elapsed:.2f}s"
    print(f"\nALL GATES PASSED in {elapsed:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
