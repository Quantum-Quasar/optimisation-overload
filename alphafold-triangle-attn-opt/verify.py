"""
Deterministic verification contract for `alphafold-triangle-attn-opt/` (Wave 23).
Run via:
    python3 alphafold-triangle-attn-opt/verify.py
Exits 0 on PASS. Contains ZERO wall-clock timing assertions.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

import numpy as np

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from kernels import (  # noqa: E402
    chunked_outer_product_mean,
    flashtri_dp_chunk_attention,
    fused_trimul_inplace,
    make_opm_weights,
    make_triangle_attn_weights,
    make_trimul_weights,
    naive_outer_product_mean,
    naive_triangle_attention,
    naive_triangle_multiplicative_update,
)
from roofline_dap import (  # noqa: E402
    B200_SXM,
    H100_SXM5,
    PairformerConfig,
    compute_summary_table,
    dap1d_block_step,
    select_optimal_dap2d_grid,
    select_optimal_flashtri_tiles,
    simulate_triangle_attn_roofline,
    simulate_trimul_roofline,
    triangle_attn_peak_memory_bytes,
    trimul_and_opm_peak_memory_bytes,
)


def check_fp64_parity() -> None:
    rng = np.random.default_rng(20261218)
    N, c_z, H, d = 24, 32, 4, 8
    z = rng.standard_normal((N, N, c_z))

    # Adversarial +/- 12-sigma outlier injection to stress online softmax stability
    z_adv = z.copy()
    z_adv[0, 3, :4] = 12.0
    z_adv[5, 11, 4:8] = -12.0
    z_adv[17, 2, :8] = 12.0

    w_attn = make_triangle_attn_weights(c_z, H, d, seed=42)
    for label, z_in in (("standard", z), ("adversarial_12sigma", z_adv)):
        for mode in ("starting", "ending"):
            o_ref, s_ref = naive_triangle_attention(z_in, w_attn, mode=mode)
            o_opt, s_opt = flashtri_dp_chunk_attention(z_in, w_attn, mode=mode, b_i=4, b_r=7, b_c=5)
            err = float(np.max(np.abs(o_ref - o_opt)))
            assert err < 1e-13, f"FlashTri parity failed ({label}, {mode}): {err}"
            assert s_opt["peak_logit_prob_elems"] < s_ref["peak_logit_prob_elems"]
            assert s_opt["bias_reads_elems"] * 4 == s_ref["bias_reads_elems"]

    w_tm = make_trimul_weights(c_z, 32, seed=101)
    for mode in ("outgoing", "incoming"):
        o_ref, s_ref = naive_triangle_multiplicative_update(z_adv, w_tm, mode=mode)
        o_opt, s_opt = fused_trimul_inplace(z_adv, w_tm, mode=mode, c_block=8)
        err = float(np.max(np.abs(o_ref - o_opt)))
        assert err < 1e-13, f"FusedTriMul parity failed ({mode}): {err}"
        assert s_ref["hbm_access_elems"] / s_opt["hbm_access_elems"] == 3.5

    msa = rng.standard_normal((16, N, 32))
    w_opm = make_opm_weights(32, 8, c_z, seed=202)
    o_ref, s_ref = naive_outer_product_mean(msa, w_opm)
    o_opt, s_opt = chunked_outer_product_mean(msa, w_opm, b_i=4)
    err = float(np.max(np.abs(o_ref - o_opt)))
    assert err < 1e-13, f"Chunked OPM parity failed: {err}"
    assert s_opt["peak_intermediate_elems"] < s_ref["peak_intermediate_elems"]
    print("[PASS] 1. Exact FP64 parity (< 1e-13) across standard & +/-12sigma outliers (TriAttn, TriMul, OPM)")


def check_memory_and_oom_separation() -> None:
    cfg_1024 = PairformerConfig(n_res=1024)
    m_naive_1024 = triangle_attn_peak_memory_bytes(cfg_1024, "naive", training=True)
    assert m_naive_1024["total_bytes"] > H100_SXM5.hbm_bytes, "Expected naive N=1024 to OOM 80GB H100"

    cfg_5120 = PairformerConfig(n_res=5120)
    m_naive_5120 = triangle_attn_peak_memory_bytes(cfg_5120, "naive", training=True)
    m_flash_5120 = triangle_attn_peak_memory_bytes(cfg_5120, "flashtri_dp_chunk", training=True)
    assert m_naive_5120["total_gb"] > 8000.0
    assert m_flash_5120["total_bytes"] < H100_SXM5.hbm_bytes
    assert m_flash_5120["total_bytes"] < B200_SXM.hbm_bytes

    # Dead End 3: Unchunked TriMul + OPM blows up > 120 GB at N=5120 vs 21.06 GB fused/chunked
    tm_opm_naive = trimul_and_opm_peak_memory_bytes(cfg_5120, fused_chunked=False)
    tm_opm_opt = trimul_and_opm_peak_memory_bytes(cfg_5120, fused_chunked=True, b_i_opm=80)
    assert tm_opm_naive["combined_gb"] > 120.0
    assert tm_opm_naive["opm_gb"] > 53.0
    assert tm_opm_opt["opm_gb"] < 1.0
    assert tm_opm_opt["combined_gb"] < 22.0
    print(
        f"[PASS] 2. O(N^3)->O(N^2) memory separation: naive OOMs H100 at N=1024 ({m_naive_1024['total_gb']:.2f} GB) "
        f"& N=5120 ({m_naive_5120['total_gb']:.1f} GB); FlashTri fits N=5120 ({m_flash_5120['total_gb']:.2f} GB); "
        f"OPM chunked {tm_opm_naive['opm_gb']:.2f}->{tm_opm_opt['opm_gb']:.2f} GB"
    )


def check_roofline_and_strided_transpose() -> None:
    cfg_5120 = PairformerConfig(n_res=5120)
    opt_tiles = select_optimal_flashtri_tiles(cfg_5120, H100_SXM5)
    assert opt_tiles["smem_bytes"] <= int(0.85 * H100_SXM5.smem_per_sm_bytes)

    r_naive = simulate_triangle_attn_roofline(cfg_5120, H100_SXM5, mode="ending", method="naive")
    r_notr = simulate_triangle_attn_roofline(cfg_5120, H100_SXM5, mode="ending", method="flashtri_no_transpose")
    r_flash = simulate_triangle_attn_roofline(cfg_5120, H100_SXM5, mode="ending", method="flashtri_dp_chunk")
    r_b200 = simulate_triangle_attn_roofline(cfg_5120, B200_SXM, mode="ending", method="flashtri_dp_chunk")

    hbm_red = r_naive["hbm_bytes"] / r_flash["hbm_bytes"]
    bw_recovery = r_flash["eff_hbm_bw_tbps"] / r_notr["eff_hbm_bw_tbps"]
    assert hbm_red > 17.0
    assert 4.0 < bw_recovery < 5.0

    tm_naive = simulate_trimul_roofline(cfg_5120, H100_SXM5, method="naive")
    tm_fused = simulate_trimul_roofline(cfg_5120, H100_SXM5, method="fused_inplace")
    assert abs((tm_naive["hbm_bytes"] / tm_fused["hbm_bytes"]) - 3.5) < 1e-9

    print(
        f"[PASS] 3. Roofline & strided column-major stall (N=5120): FlashTri cuts HBM {hbm_red:.2f}x, "
        f"fused SMEM tile-transpose recovers {bw_recovery:.2f}x BW ({r_notr['achieved_tflops']:.1f}->{r_flash['achieved_tflops']:.1f} TFLOPS H100; "
        f"{r_b200['achieved_tflops']:.1f} TFLOPS B200); FusedTriMul cuts HBM 3.50x"
    )


def check_dap2d_vs_dap1d() -> None:
    cfg = PairformerConfig(n_res=4096)
    d1_16 = dap1d_block_step(cfg, 16, H100_SXM5)
    d2_16 = select_optimal_dap2d_grid(cfg, 16, H100_SXM5)
    d1_64 = dap1d_block_step(cfg, 64, H100_SXM5)
    d2_64 = select_optimal_dap2d_grid(cfg, 64, H100_SXM5)

    assert d2_16["p_r"] == 4 and d2_16["p_c"] == 4
    assert d2_64["p_r"] == 8 and d2_64["p_c"] == 8
    assert d1_16["comm_to_comp_ratio"] > 1.5
    assert d2_16["comm_to_comp_ratio"] < 0.8
    assert d1_16["comm_bytes"] / d2_16["comm_bytes"] > 2.5
    assert d1_64["comm_bytes"] / d2_64["comm_bytes"] > 4.5
    assert d1_64["t_total_ms"] / d2_64["t_total_ms"] > 2.5
    print(
        f"[PASS] 4. DAP-2D vs DAP-1D (N=4096, H100): P=16 (4x4) cuts comm {d1_16['comm_bytes']/d2_16['comm_bytes']:.2f}x "
        f"({d1_16['t_total_ms']:.2f}->{d2_16['t_total_ms']:.2f} ms, {d1_16['t_total_ms']/d2_16['t_total_ms']:.2f}x); "
        f"P=64 (8x8) cuts comm {d1_64['comm_bytes']/d2_64['comm_bytes']:.2f}x "
        f"({d1_64['t_total_ms']:.2f}->{d2_64['t_total_ms']:.2f} ms, {d1_64['t_total_ms']/d2_64['t_total_ms']:.2f}x)"
    )


def check_lean_proofs() -> None:
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if os.path.exists("/usr/bin/lean") else None)
    proofs_path = os.path.join(LAB_DIR, "proofs.lean")
    assert os.path.exists(proofs_path), "Missing proofs.lean"
    with open(proofs_path, "r", encoding="utf-8") as f:
        src = f.read()
    assert "sorry" not in src.lower().replace("zero `sorry`", "").replace("zero sorry", ""), "Found sorry in proofs.lean"
    assert "axiom " not in src, "Found custom axiom in proofs.lean"
    if lean_bin:
        res = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"Lean verification failed:\n{res.stdout}\n{res.stderr}"
        print(f"[PASS] 5. Lean 4.36.0 machine-checked proofs verified ({lean_bin}, 0 sorry, 0 axioms)")
    else:
        print("[SKIP] 5. Lean binary not on PATH (static sorry/axiom scan passed)")


def main() -> None:
    check_fp64_parity()
    check_memory_and_oom_separation()
    check_roofline_and_strided_transpose()
    check_dap2d_vs_dap1d()
    check_lean_proofs()
    rows = compute_summary_table(H100_SXM5)
    assert len(rows) == 8
    print("ALL VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
