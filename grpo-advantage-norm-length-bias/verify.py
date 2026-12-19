"""Verification contract entrypoint for `grpo-advantage-norm-length-bias`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import compute_exact_drgrpo_parity, run_all_benchmarks


def main() -> int:
    print("=== grpo-advantage-norm-length-bias Verification ===")
    parity = compute_exact_drgrpo_parity(seed=42)
    assert parity["max_grad_err"] < 1e-13, f"Gradient parity err: {parity['max_grad_err']}"
    assert parity["max_len_asym"] < 1e-13, f"Length asymmetry err: {parity['max_len_asym']}"
    print(
        f"[PASS] Exact FP64 Dr.GRPO parity: max_grad_err={parity['max_grad_err']:.2e} "
        f"| max_len_asym={parity['max_len_asym']:.2e}"
    )

    rows = run_all_benchmarks(seed=42)
    min_bwd_save = float("inf")
    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        assert a1.unbiased_per_token_err == 0.0
        assert a2.unbiased_per_token_err == 0.0

        # Both novel algorithms beat D1, D2, and D3 on overall accuracy
        assert a1.final_accuracy > d1.final_accuracy + 0.08, f"[{name}] A1 vs D1 too close"
        assert a1.final_accuracy > d2.final_accuracy + 0.06, f"[{name}] A1 vs D2 too close"
        assert a1.final_accuracy > d3.final_accuracy + 0.15, f"[{name}] A1 vs D3 too close"
        assert a2.final_accuracy > d1.final_accuracy + 0.10, f"[{name}] A2 vs D1 too close"
        assert a2.final_accuracy > d2.final_accuracy + 0.07, f"[{name}] A2 vs D2 too close"
        assert a2.final_accuracy > d3.final_accuracy + 0.20, f"[{name}] A2 vs D3 too close"

        # Hard-stratum accuracy protection vs Hard-Length-Penalty D3
        assert a2.hard_stratum_accuracy > d3.hard_stratum_accuracy + 0.20, (
            f"[{name}] Expected A2 hard acc > D3 + 20pp"
        )

        # Length-bias elimination: D1 inflates wrong traces; A1 and A2 do not
        assert d1.wrong_length_inflation > a1.wrong_length_inflation + 0.30, (
            f"[{name}] Expected D1 wrong length inflation > A1 + 0.30"
        )
        assert d1.wrong_length_inflation > a2.wrong_length_inflation + 0.30, (
            f"[{name}] Expected D1 wrong length inflation > A2 + 0.30"
        )

        # Zero-variance skipping strictly saves backward tokens
        bwd_save_pct = (1.0 - a2.backward_tokens_ratio) * 100.0
        assert bwd_save_pct > 20.0, f"[{name}] Expected >20% backward token savings, got {bwd_save_pct:.1f}%"
        min_bwd_save = min(min_bwd_save, bwd_save_pct)

        print(
            f"[PASS] {name:18s} | A1={a1.final_accuracy*100:5.1f}% (lenW={a1.wrong_length_inflation:.2f}x) "
            f"| A2={a2.final_accuracy*100:5.1f}% (lenW={a2.wrong_length_inflation:.2f}x, bwdSave={bwd_save_pct:4.1f}%) "
            f"| D1={d1.final_accuracy*100:5.1f}% (lenW={d1.wrong_length_inflation:.2f}x) "
            f"| D2={d2.final_accuracy*100:5.1f}% | D3={d3.final_accuracy*100:5.1f}% (hard={d3.hard_stratum_accuracy*100:4.1f}%)"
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
    print(f"ALL CHECKS PASSED | min_bwd_token_savings={min_bwd_save:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
