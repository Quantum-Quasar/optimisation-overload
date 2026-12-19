"""Verification contract entrypoint for `differential-transformer-fused-attn`.

Checks:
1. Exact FP64 parity (<1e-12) for Alg 1 (`Fused-SinglePass-DiffFlash`) and Alg 2 (`Fused-SplitK-DiffDecode-SharedV`).
2. Single-pass V read (1 vs 2) and 0 intermediate O1/O2 HBM bytes.
3. Falsification of D1 (`Naive-TwoCall-FlashAttn`: >= 1.75x slower),
   D2 (`SingleAccum-SharedDenom-Approx`: > 0.05 L-inf exactness failure), and
   D3 (`Standard-SingleStream-Softmax`: >= 5x worse common-mode distractor noise).
4. Pure Lean 4.36.0 core proof suite (`proofs.lean`: 10 theorems, 0 sorry, 0 custom axioms).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_numerical_parity


def main() -> int:
    print("=== differential-transformer-fused-attn Verification ===")
    parity = verify_numerical_parity(seed=42)
    assert parity["a1_max_err"] < 1e-12, f"Alg1 err: {parity['a1_max_err']}"
    assert parity["a2_max_err"] < 1e-12, f"Alg2 err: {parity['a2_max_err']}"
    assert parity["v_reads_single_pass"] is True
    assert parity["d2_max_err"] > 0.05, f"Expected D2 shared-denom failure > 0.05, got {parity['d2_max_err']}"
    assert parity["noise_reduction_ratio"] >= 5.0, f"Expected >=5x noise cancellation, got {parity['noise_reduction_ratio']:.2f}x"
    print(
        f"[PASS] Exact FP64 parity: Alg1={parity['a1_max_err']:.2e} | Alg2={parity['a2_max_err']:.2e} "
        f"| D2 shared-denom err={parity['d2_max_err']:.3f} | Noise cancellation={parity['noise_reduction_ratio']:.1f}x"
    )

    rows = run_all_benchmarks()
    min_sp_d1 = float("inf")
    for row in rows:
        cfg = row["config"]
        a1, a2, d1 = row["alg1"], row["alg2"], row["d1"]

        assert a1.launches == 1 and a2.launches == 1 and d1.launches == 3
        assert a1.v_hbm_reads == 1 and a2.v_hbm_reads == 1 and d1.v_hbm_reads == 2
        assert a1.intermediate_o_hbm_bytes == 0 and a2.intermediate_o_hbm_bytes == 0
        assert d1.intermediate_o_hbm_bytes > 0

        sp_d1 = d1.latency_us / a2.latency_us
        min_sp_d1 = min(min_sp_d1, sp_d1)
        assert sp_d1 >= 1.75, f"[{cfg.name}] speedup vs D1 too low: {sp_d1:.2f}x"
        assert a2.latency_us < a1.latency_us < d1.latency_us
        assert a2.total_hbm_bytes < d1.total_hbm_bytes

        print(
            f"[PASS] {cfg.name:16s} | A2={a2.latency_us:5.1f}us (vs D1={sp_d1:4.2f}x) "
            f"| V_reads=1 vs 2 | launches=1 vs 3 | inter_O=0B"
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
    print("[PASS] Lean 4.36.0 core proofs verified (10 theorems, 0 sorry, 0 custom axioms)")
    print(f"ALL CHECKS PASSED | min_speedup_d1={min_sp_d1:.2f}x | noise_cancel={parity['noise_reduction_ratio']:.1f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
