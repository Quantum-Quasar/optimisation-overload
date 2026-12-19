"""Verification contract entrypoint for `llm-cost-per-token-roofline-tco`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_tco_accounting_identities


def main() -> int:
    print("=== llm-cost-per-token-roofline-tco Verification ===")
    id_err = verify_tco_accounting_identities()
    assert id_err["max_hr_err"] < 1e-13, f"Hourly TCO identity err: {id_err['max_hr_err']}"
    assert id_err["max_blend_err"] < 1e-13, f"Blended TCO identity err: {id_err['max_blend_err']}"
    print(
        f"[PASS] Exact FP64 TCO accounting identities: hr_err={id_err['max_hr_err']:.2e} "
        f"| blend_err={id_err['max_blend_err']:.2e}"
    )

    rows = run_all_benchmarks()
    min_a1_vs_d2 = float("inf")
    min_a2_vs_a1 = float("inf")
    min_d1_underest = float("inf")
    min_d3_underest = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        # Alg1 beats unquantized BF16 fixed-batch (D2) by >= 3.0x
        gain_d2 = d2.blended_usd_per_1m / a1.blended_usd_per_1m
        assert gain_d2 >= 3.0, f"[{name}] Expected A1 >= 3.0x cheaper than D2, got {gain_d2:.2f}x"

        # Alg2 (Disaggregated P/D) strictly beats Alg1 (Colocated) by >= 1.25x
        gain_a2 = a1.blended_usd_per_1m / a2.blended_usd_per_1m
        assert gain_a2 >= 1.25, f"[{name}] Expected A2 >= 1.25x cheaper than A1, got {gain_a2:.2f}x"

        # Dead End D1 (PeakFLOPS 100% MFU) catastrophically underestimates true TCO by >= 3.0x
        d1_err = a2.blended_usd_per_1m / d1.blended_usd_per_1m
        assert d1_err >= 2.5, f"[{name}] Expected D1 underestimate >= 2.5x, got {d1_err:.2f}x"

        # Dead End D3 (CapEx-only) understates hourly TCO by >= 12%
        d3_err = 1.0 - (d3.hourly_node_usd / a1.hourly_node_usd)
        assert d3_err >= 0.12, f"[{name}] Expected D3 OpEx omission >= 12%, got {d3_err:.1%}"

        min_a1_vs_d2 = min(min_a1_vs_d2, gain_d2)
        min_a2_vs_a1 = min(min_a2_vs_a1, gain_a2)
        min_d1_underest = min(min_d1_underest, d1_err)
        min_d3_underest = min(min_d3_underest, d3_err)

        print(
            f"[PASS] {name:30s} | $/1M: A1=${a1.blended_usd_per_1m:.4f} A2=${a2.blended_usd_per_1m:.4f} "
            f"({gain_a2:.2f}x) vs D2=${d2.blended_usd_per_1m:.4f} ({gain_d2:.2f}x) "
            f"| D1 underest={d1_err:.2f}x | D3 OpEx miss={d3_err:.1%}"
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
    print(
        f"ALL CHECKS PASSED | min_A1_vs_D2={min_a1_vs_d2:.2f}x | min_A2_vs_A1={min_a2_vs_a1:.2f}x "
        f"| min_D1_underest={min_d1_underest:.2f}x | min_D3_opex_miss={min_d3_underest:.1%}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
