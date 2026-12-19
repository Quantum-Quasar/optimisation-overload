"""Deterministic verification entrypoint for point-cloud-3d-sparse-conv-opt."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from simulator import evaluate_all_pathways, verify_dense_vs_sparse_fp64_parity


def main() -> int:
    # 1. Exact dense-vs-sparse FP64 parity & 0 rulebook mismatches
    rel_err, mismatches = verify_dense_vs_sparse_fp64_parity(seed=123)
    assert mismatches == 0, f"Rulebook mismatches detected: {mismatches}"
    assert rel_err < 1e-13, f"Dense-vs-Sparse FP64 parity failed: {rel_err}"

    # 2. Pathway benchmark verification (deterministic, no wall-clock assertions)
    res = evaluate_all_pathways(shape=(256, 256, 32), c_in=64, c_out=64, seed=42)
    dense = res["Dense-3D-Conv-Fallback"]
    oa = res["OpenAddress-Hash-HighLoad-Rulebook"]
    explicit = res["Naive-27Launch-ExplicitGather-SSC"]
    hf = res["HashFree-SortedRadix-Rulebook"]
    fused = res["BitmaskFused-ImplicitGEMM-SSC"]

    # Novel 1: HashFree-SortedRadix-Rulebook
    assert hf.max_lookup_probes <= 14
    probe_avg_ratio = oa.avg_lookup_probes / hf.avg_lookup_probes
    probe_max_ratio = oa.max_lookup_probes / hf.max_lookup_probes
    assert probe_avg_ratio > 4.0, f"Expected >4x lower avg probes vs OpenAddress, got {probe_avg_ratio:.2f}x"
    assert probe_max_ratio > 20.0, f"Expected >20x lower max tail probes vs OpenAddress, got {probe_max_ratio:.2f}x"

    # Novel 2: BitmaskFused-ImplicitGEMM-SSC
    assert fused.rel_l2_error < 1e-13
    assert fused.kernel_launches == 1 and explicit.kernel_launches == 27
    hbm_red_vs_explicit = explicit.hbm_traffic_mb / fused.hbm_traffic_mb
    buf_red_vs_explicit = explicit.peak_buffer_mb / fused.peak_buffer_mb
    flops_red_vs_dense = dense.effective_gflops / fused.effective_gflops
    assert hbm_red_vs_explicit > 4.5, f"Expected >4.5x HBM traffic reduction, got {hbm_red_vs_explicit:.2f}x"
    assert buf_red_vs_explicit > 2.5, f"Expected >2.5x buffer reduction, got {buf_red_vs_explicit:.2f}x"
    assert flops_red_vs_dense > 4000.0, f"Expected >4000x FLOP reduction vs dense, got {flops_red_vs_dense:.1f}x"

    # 3. Validate canonical v1 claim.json schema
    claim_path = os.path.join(LAB_DIR, "claim.json")
    with open(claim_path, "r", encoding="utf-8") as f:
        claim = json.load(f)
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "point-cloud-3d-sparse-conv-opt"
    assert len(claim["claims"]) >= 4

    # 4. Verify Lean 4 proofs if lean is available
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if os.path.exists("/usr/bin/lean") else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, os.path.join(LAB_DIR, "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"

    print(
        f"PASS: point-cloud-3d-sparse-conv-opt | FP64_rel_L2={rel_err:.2e} | mismatches={mismatches} | "
        f"HF_vs_OA_probes={probe_avg_ratio:.2f}x(avg)/{probe_max_ratio:.1f}x(max) | "
        f"Fused_vs_27Launch_HBM={hbm_red_vs_explicit:.2f}x | buf={buf_red_vs_explicit:.2f}x | "
        f"vs_Dense_FLOPs={flops_red_vs_dense:.0f}x"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
