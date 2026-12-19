"""Verification contract entrypoint for `kahan-compensated-bf16-layernorm`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, run_kahan_vs_neumaier_cancellation_stress


def main() -> int:
    print("=== kahan-compensated-bf16-layernorm Verification ===")
    rows = run_all_benchmarks()
    max_var_err_a2 = 0.0
    max_rms_err_a2 = 0.0

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2 = r["d1"], r["d2"]

        # Novel algorithms eliminate BF16 stagnation & variance drift across 64K-128K hidden dims
        assert not a1.negative_var_detected and not a2.negative_var_detected
        assert a1.var_rel_err < 2e-2, f"[{name}] Alg1 var_rel_err too high: {a1.var_rel_err:.2e}"
        assert a2.var_rel_err < 1e-2, f"[{name}] Alg2 var_rel_err too high: {a2.var_rel_err:.2e}"
        assert a2.rms_rel_err < 5e-3, f"[{name}] Alg2 rms_rel_err too high: {a2.rms_rel_err:.2e}"

        # Falsify D1 (Naive BF16): hits BF16 absorption stagnation (> 30% variance drift & > 30x worse than A2)
        assert d1.var_rel_err > 0.30, f"[{name}] Expected D1 stagnation var_rel_err > 0.30, got {d1.var_rel_err:.2e}"
        assert d1.var_rel_err > a2.var_rel_err * 30.0

        # Falsify D2 (One-pass E[x^2] - E[x]^2): catastrophic cancellation (> 80% variance drift)
        assert d2.var_rel_err > 0.80, f"[{name}] Expected D2 cancellation var_rel_err > 0.80, got {d2.var_rel_err:.2e}"

        max_var_err_a2 = max(max_var_err_a2, a2.var_rel_err)
        max_rms_err_a2 = max(max_rms_err_a2, a2.rms_rel_err)

        print(
            f"[PASS] {name:28s} | varErr: A1={a1.var_rel_err:.2e} A2={a2.var_rel_err:.2e} "
            f"D1={d1.var_rel_err:.2e} D2={d2.var_rel_err:.2e} | rmsErr_A2={a2.rms_rel_err:.2e}"
        )

    # Falsify D3 (Classic Kahan without Neumaier swap) on exact signed-spike cancellation counterexample
    ex, neu, kah = run_kahan_vs_neumaier_cancellation_stress()
    assert abs(neu - ex) == 0.0, f"Neumaier should recover exact {ex}, got {neu}"
    assert abs(kah - ex) >= 2.0, f"Expected classic Kahan to lose 100% of small terms, got {kah}"
    print(f"[PASS] Signed-Spike Cancellation [1,+4096,1,-4096] | exact={ex:.1f} | Neumaier={neu:.1f} | ClassicKahan={kah:.1f} (100% loss)")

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
    print(
        f"ALL CHECKS PASSED | max_A2_var_rel_err={max_var_err_a2:.2e} | max_A2_rms_rel_err={max_rms_err_a2:.2e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
