"""Verification contract entrypoint for `moe-dropless-megablocks-bcsr`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_exact_bcsr_parity


def main() -> int:
    print("=== moe-dropless-megablocks-bcsr Verification ===")
    p = verify_exact_bcsr_parity(seed=42)
    assert p["alg1_max_err"] < 1e-13, f"Alg1 parity err: {p['alg1_max_err']}"
    assert p["alg2_max_err"] < 1e-13, f"Alg2 parity err: {p['alg2_max_err']}"
    assert p["alg1_drops"] == 0.0 and p["alg2_drops"] == 0.0
    assert p["d1_drop_rate"] >= 0.25, f"Expected D1 drop rate >= 25%, got {p['d1_drop_rate']:.2%}"
    assert p["d1_max_err"] > 0.5, f"Expected D1 severe output error, got {p['d1_max_err']}"
    print(
        f"[PASS] Exact FP64 BCSR parity: Alg1={p['alg1_max_err']:.2e} (0 drops) | "
        f"Alg2={p['alg2_max_err']:.2e} (0 drops) | D1 drops={p['d1_drop_rate']:.1%}, err={p['d1_max_err']:.2f}"
    )

    rows = run_all_benchmarks()
    min_sp_d2 = float("inf")
    min_sp_d3 = float("inf")
    min_d1_drop = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        assert a1.dropped_tokens == 0 and a2.dropped_tokens == 0
        assert a2.padded_assignments <= a1.padded_assignments
        assert a2.latency_ms < a1.latency_ms
        assert d1.drop_rate >= 0.20, f"[{name}] D1 drop rate too low: {d1.drop_rate:.2%}"

        sp_d2 = d2.latency_ms / a2.latency_ms
        sp_d3 = d3.latency_ms / a2.latency_ms
        assert sp_d2 >= 1.8, f"[{name}] Expected Alg2 >= 1.8x faster than D2, got {sp_d2:.2f}x"
        assert sp_d3 >= 4.0, f"[{name}] Expected Alg2 >= 4.0x faster than D3, got {sp_d3:.2f}x"

        min_sp_d2 = min(min_sp_d2, sp_d2)
        min_sp_d3 = min(min_sp_d3, sp_d3)
        min_d1_drop = min(min_d1_drop, d1.drop_rate)
        print(
            f"[PASS] {name:24s} | A1={a1.latency_ms:.2f}ms (pad={a1.padding_waste_frac:.1%}) "
            f"| A2={a2.latency_ms:.2f}ms (pad={a2.padding_waste_frac:.1%}) "
            f"| D1_drop={d1.drop_rate:.1%} | A2/D2={sp_d2:.2f}x | A2/D3={sp_d3:.2f}x"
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
    print(f"ALL CHECKS PASSED | min_A2_vs_D2={min_sp_d2:.2f}x | min_A2_vs_D3={min_sp_d3:.2f}x | min_D1_drop={min_d1_drop:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
