"""Verification entrypoint for Wave 76 Lab 3: speculative-eagle3-feature-fuse."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulator import H100_70B_EAGLE3_SPEC, evaluate_all_eagle_methods


def main() -> int:
    # 1. Pure Lean 4.36.0 core proof check
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proofs.lean")
    assert os.path.exists(lean_bin), f"Lean binary not found at {lean_bin}"
    proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"

    # 2. Evaluate all EAGLE-3 methods & dead-end baselines
    res = evaluate_all_eagle_methods(H100_70B_EAGLE3_SPEC)
    tri = res["eagle3_trilayer"]
    adap = res["eagle3_adaptive_depth"]
    d1 = res["d1_eagle1_toplayer"]
    d2 = res["d2_alllayer_concat"]
    d3 = res["d3_fixed_deep_k12"]

    # Exactness contract: lossless speculative rejection sampling (TVD < 1e-13)
    for m in res.values():
        assert m.max_tvd_fp64 < 1e-13, f"{m.method} TVD={m.max_tvd_fp64}"

    # Claim C1: EAGLE3-TriLayer-Fuse-Head beats EAGLE-1 (D1), AllLayer-Concat (D2), and K=12 (D3)
    assert tri.speedup_vs_ar > d1.speedup_vs_ar * 1.30
    assert tri.speedup_vs_ar > d2.speedup_vs_ar * 2.00
    assert tri.speedup_vs_ar > d3.speedup_vs_ar
    assert tri.draft_step_ms < d2.draft_step_ms * 0.20

    # Claim C2: Entropy-Adaptive-EAGLE3-Depth strictly beats TriLayer fixed-K and all baselines
    assert adap.speedup_vs_ar > tri.speedup_vs_ar * 1.05
    assert adap.high_entropy_speedup > d3.high_entropy_speedup * 1.35
    assert adap.high_entropy_speedup > tri.high_entropy_speedup * 1.10

    # Dead-end falsifications
    assert d2.high_entropy_speedup < 0.70  # net slowdown on high-entropy spans!
    assert d3.high_entropy_speedup < 1.05  # near-zero gain on high-entropy spans

    print(
        f"[H100-70B-80L EAGLE-3] "
        f"TriLayer={tri.speedup_vs_ar:.2f}x (tau={tri.mean_accepted_len:.2f}) | "
        f"Adaptive={adap.speedup_vs_ar:.2f}x (high_ent={adap.high_entropy_speedup:.2f}x) | "
        f"D1_EAGLE1={d1.speedup_vs_ar:.2f}x | D2_All80={d2.speedup_vs_ar:.2f}x (high_ent={d2.high_entropy_speedup:.2f}x) | "
        f"D3_K12={d3.speedup_vs_ar:.2f}x (high_ent={d3.high_entropy_speedup:.2f}x) | TVD={adap.max_tvd_fp64:.1e}"
    )
    print("PASS: speculative-eagle3-feature-fuse verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
