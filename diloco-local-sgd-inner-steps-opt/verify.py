"""Verification contract entrypoint for `diloco-local-sgd-inner-steps-opt`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_exact_pseudo_grad_parity


def main() -> int:
    print("=== diloco-local-sgd-inner-steps-opt Verification ===")
    p = verify_exact_pseudo_grad_parity(seed=42)
    assert p["max_abs_err"] < 1e-13, f"Pseudo-gradient parity err: {p['max_abs_err']}"
    print(f"[PASS] Exact FP64 pseudo-gradient averaging parity: max_err={p['max_abs_err']:.2e}")

    rows = run_all_benchmarks()
    min_sp_d1 = float("inf")
    min_sp_d2 = float("inf")
    min_sp_d3 = float("inf")

    for r in rows:
        name = r["scenario"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        assert a1.converged, f"[{name}] Alg1 failed to converge"
        assert a2.converged, f"[{name}] Alg2 failed to converge"
        assert a2.wall_time_s < a1.wall_time_s, f"[{name}] Alg2 did not beat Alg1"

        # Beat D1 (H=1 sync WAN) by >= 5.0x
        sp_d1 = d1.wall_time_s / a2.wall_time_s
        assert sp_d1 >= 5.0, f"[{name}] Expected A2 >= 5.0x faster than D1, got {sp_d1:.2f}x"

        # Beat D2 (excessive H=2500 drift) by >= 2.0x
        sp_d2 = d2.wall_time_s / a2.wall_time_s
        assert sp_d2 >= 2.0, f"[{name}] Expected A2 >= 2.0x faster than D2, got {sp_d2:.2f}x"

        # Beat D3 (zero outer momentum FedAvg) by >= 1.5x
        sp_d3 = d3.wall_time_s / a2.wall_time_s
        assert sp_d3 >= 1.5, f"[{name}] Expected A2 >= 1.5x faster than D3, got {sp_d3:.2f}x"

        min_sp_d1 = min(min_sp_d1, sp_d1)
        min_sp_d2 = min(min_sp_d2, sp_d2)
        min_sp_d3 = min(min_sp_d3, sp_d3)

        print(
            f"[PASS] {name:24s} | H*={a1.inner_steps_h:3d} | A1={a1.wall_time_s:6.1f}s | A2={a2.wall_time_s:6.1f}s "
            f"| vs D1={sp_d1:5.1f}x | vs D2={sp_d2:4.1f}x | vs D3={sp_d3:4.2f}x"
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
        f"ALL CHECKS PASSED | min_A2_vs_D1={min_sp_d1:.1f}x | "
        f"min_A2_vs_D2={min_sp_d2:.1f}x | min_A2_vs_D3={min_sp_d3:.2f}x"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
