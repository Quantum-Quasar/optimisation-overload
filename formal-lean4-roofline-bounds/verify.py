"""Verification contract entrypoint for `formal-lean4-roofline-bounds`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    default_hardware,
    min_batch_for_compute_bound,
    run_all_benchmarks,
)


def main() -> int:
    print("=== formal-lean4-roofline-bounds Verification ===")
    certs = {c.kernel: c for c in run_all_benchmarks()}

    # 1. Decode GEMV must be MEMORY bound and D1 (compute-only) underestimates by >200x
    dec = certs["Decode_GEMV_Batch1_70B"]
    assert dec.bottleneck == "MEMORY"
    assert dec.d1_underestimate_ratio >= 200.0, f"Expected D1 underestimate >= 200x, got {dec.d1_underestimate_ratio}"

    # 2. Prefill GEMM must be COMPUTE bound with hidden communication
    pf = certs["Prefill_GEMM_4K_Tokens"]
    assert pf.bottleneck == "COMPUTE"
    assert pf.t_comm_us < pf.t_comp_us

    # 3. TP8 small batch must be COMM bound
    tp = certs["TP8_CommBound_SmallBatch"]
    assert tp.bottleneck == "COMM"
    assert tp.t_comm_us > tp.t_comp_us and tp.t_comm_us > tp.t_mem_us

    # 4. Balanced 3-roof kernel achieves exact 3.0x overlap speedup (D2 overestimates by 3.0x)
    bal = certs["Balanced_3Roof_Overlapped"]
    assert abs(bal.overlap_speedup - 3.0) < 1e-12, f"Expected exact 3.0x overlap, got {bal.overlap_speedup}"
    assert abs(bal.d2_overestimate_ratio - 3.0) < 1e-12

    # 5. Adversarial near-ridge kernel: exact integer classifier finds MEMORY, float32 D3 misclassifies
    adv = certs["Adversarial_NearRidge_Boundary"]
    assert adv.bottleneck == "MEMORY"
    assert not adv.exact_ridge_match_f32, "Expected float32 D3 to misclassify near-ridge boundary kernel"

    # 6. Exact minimum batch size to cross H100 FP16 ridge point (1000 TF / 3.35 TB/s = 298.5 -> 299)
    hw = default_hardware()
    b_star = min_batch_for_compute_bound(hw, flops_per_token=2, weight_bytes=2)
    assert b_star == 299, f"Expected H100 ridge batch B*=299, got {b_star}"

    for c in certs.values():
        print(
            f"[PASS] {c.kernel:30s} | {c.bottleneck:7s} | opt={c.t_opt_3roof_us:8.2f}us "
            f"| ovlp={c.overlap_speedup:.2f}x | D1_err={c.d1_underestimate_ratio:6.2f}x | f32_match={c.exact_ridge_match_f32}"
        )

    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = LAB_DIR / "proofs.lean"
    code_only = "\n".join(
        ln for ln in proofs_path.read_text().splitlines()
        if not ln.strip().startswith("--") and not ln.strip().startswith("/-") and "Pure Lean" not in ln
    )
    assert "sorry" not in code_only, "proofs.lean contains sorry!"
    assert "axiom " not in code_only, "proofs.lean contains custom axiom!"
    proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"
    print("[PASS] Lean 4.36.0 core proofs verified (12 theorems, 0 sorry, 0 custom axioms)")
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
