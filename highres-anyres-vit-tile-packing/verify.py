"""Deterministic verification entrypoint for highres-anyres-vit-tile-packing."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from simulator import evaluate_all_pathways, verify_ragged_fp64_parity


def main() -> int:
    # 1. Exact FP64 parity & zero cross-sample leakage
    rel_err, leakage = verify_ragged_fp64_parity([256, 768, 512, 1024], d_model=32, seed=123)
    assert rel_err < 1e-13, f"FP64 parity failed: rel_err={rel_err}"
    assert leakage == 0.0, f"Cross-sample leakage detected: {leakage}"

    # 2. Pathway benchmark verification (deterministic, no wall-clock assertions)
    res = evaluate_all_pathways(num_samples=128, batch_size=16, bin_capacity=8192, num_ranks=8, seed=42)
    rect = res["Rectangular-PadToMax-Batching"]
    bucket = res["Fixed-Bucket-Quantized-Padding"]
    bfd = res["RaggedCuSeqlens-BFD-Packer"]
    tok = res["TokenOnly-LPT-Packing"]
    quad = res["CostAware-QuadBalance-BinPacker"]

    # Novel 1: RaggedCuSeqlens-BFD-Packer
    assert bfd.token_padding_ratio == 0.0
    assert bfd.quad_waste_ratio == 0.0
    flops_speedup_vs_rect = rect.total_flops_g / bfd.total_flops_g
    flops_speedup_vs_bucket = bucket.total_flops_g / bfd.total_flops_g
    assert flops_speedup_vs_rect > 4.5, f"Expected >4.5x FLOP reduction vs rect, got {flops_speedup_vs_rect:.2f}x"
    assert flops_speedup_vs_bucket > 1.35, f"Expected >1.35x FLOP reduction vs bucket, got {flops_speedup_vs_bucket:.2f}x"

    # Novel 2: CostAware-QuadBalance-BinPacker
    assert quad.rank_imbalance < 1.01, f"Expected rank imbalance <1.01x, got {quad.rank_imbalance:.4f}x"
    assert tok.rank_imbalance > 1.35, f"Expected TokenOnly imbalance >1.35x, got {tok.rank_imbalance:.4f}x"
    dp_speedup_vs_tok = tok.total_flops_g / quad.total_flops_g
    assert dp_speedup_vs_tok > 1.35, f"Expected >1.35x DP effective FLOP reduction, got {dp_speedup_vs_tok:.2f}x"

    # 3. Validate canonical v1 claim.json schema
    claim_path = os.path.join(LAB_DIR, "claim.json")
    with open(claim_path, "r", encoding="utf-8") as f:
        claim = json.load(f)
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "highres-anyres-vit-tile-packing"
    assert len(claim["claims"]) >= 4

    # 4. Verify Lean 4 proofs if lean is available
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if os.path.exists("/usr/bin/lean") else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, os.path.join(LAB_DIR, "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"

    print(
        f"PASS: highres-anyres-vit-tile-packing | FP64_rel_L2={rel_err:.2e} | leakage={leakage:.1e} | "
        f"BFD_vs_Rect={flops_speedup_vs_rect:.2f}x | BFD_vs_Bucket={flops_speedup_vs_bucket:.2f}x | "
        f"QuadBal_imb={quad.rank_imbalance:.4f}x (vs TokenOnly={tok.rank_imbalance:.4f}x, {dp_speedup_vs_tok:.2f}x DP speedup)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
