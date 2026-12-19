"""Verification script for Lab 2: kv-cache-compression-svd-lowrank."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    KVConfig,
    brand_incremental_svd,
    exact_attention,
    fused_lowrank_attention,
    generate_streaming_kv_and_queries,
    run_benchmark,
)


def main() -> int:
    res = run_benchmark(seed=42)
    brand = res["Incremental-BrandSVD-FusedProj"]
    resid = res["Residual-Protected-Oja-LowRank"]
    full = res["Full-Recompute-SVD-PerBlock"]
    static = res["Static-Prefill-Basis-NoUpdate"]
    naive = res["Naive-Decompress-Before-Attn"]

    # 1. Exact algebraic parity between fused projection attention and decompressed attention
    cfg = KVConfig()
    K, V, Q = generate_streaming_kv_and_queries(cfg, seed=42)
    C_K, U_K, _ = brand_incremental_svd(K, cfg.block_size, cfg.base_rank, cfg.energy_threshold)
    C_V, U_V, _ = brand_incremental_svd(V, cfg.block_size, cfg.base_rank, cfg.energy_threshold)
    out_fused, _ = fused_lowrank_attention(Q, C_K, U_K, C_V, U_V)
    out_decomp, _ = exact_attention(Q, C_K @ U_K.T, C_V @ U_V.T)
    parity_err = float(np.max(np.abs(out_fused - out_decomp)))
    assert parity_err < 1e-12, f"Fused projection parity broken: {parity_err}"

    # 2. Novel methods achieve >= 4.4x compression, >= 77% HBM savings, and bounded error
    assert brand.compression_ratio >= 5.0
    assert brand.hbm_savings_vs_full >= 0.80
    assert brand.k_rel_frob_err < 0.09
    assert brand.attn_out_rel_l2_err < 0.14
    assert resid.compression_ratio >= 4.4
    assert resid.hbm_savings_vs_full >= 0.77
    assert resid.k_rel_frob_err < 0.09

    # 3. Novel methods beat all 3 falsified dead-end baselines on their failure axes
    assert full.compress_mflops > brand.compress_mflops * 6.5
    assert static.attn_out_rel_l2_err > brand.attn_out_rel_l2_err * 2.5
    assert static.k_rel_frob_err > brand.k_rel_frob_err * 2.5
    assert naive.hbm_savings_vs_full < -1.0  # Worse than uncompressed!

    # 4. Lean 4 proof check if available
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"

    print(
        f"PASS: BrandSVD={brand.compression_ratio:.2f}x ({brand.hbm_savings_vs_full*100:.1f}% HBM sav, "
        f"{brand.compress_mflops:.1f} MFLOPs, AttnL2={brand.attn_out_rel_l2_err:.4f}, fused_parity={parity_err:.2e}) | "
        f"FullSVD={full.compress_mflops:.1f} MFLOPs | Static AttnL2={static.attn_out_rel_l2_err:.4f} | "
        f"Naive HBM sav={naive.hbm_savings_vs_full*100:.1f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
