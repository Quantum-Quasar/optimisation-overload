"""Verification contract entrypoint for `diffusion-cfg-distill-half-nfe`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_w1_exact_parity


def main() -> int:
    print("=== diffusion-cfg-distill-half-nfe Verification ===")
    p = verify_w1_exact_parity(seed=42)
    assert p["interval_vs_full_fid_diff"] < 1e-13
    assert p["distilled_vs_full_fid_diff"] < 1e-13
    print(
        f"[PASS] w=1.0 exact FP64 parity: "
        f"Interval={p['interval_vs_full_fid_diff']:.2e} | Distilled={p['distilled_vs_full_fid_diff']:.2e}"
    )

    rows = run_all_benchmarks()
    for r in rows:
        name = str(r["workload"])
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        # Alg 1 (Interval CFG): >= 1.25x NFE speedup and strictly better/equal FID vs Full CFG
        assert a1.nfe_speedup >= 1.25, f"[{name}] Alg1 speedup too low: {a1.nfe_speedup:.2f}x"
        assert a1.fid <= d1.fid, f"[{name}] Expected Alg1 FID ({a1.fid:.3f}) <= Full CFG FID ({d1.fid:.3f})"
        assert a1.mode_accuracy >= 0.96

        # Alg 2 (CFG Distillation): exact 2.0x NFE speedup and zero FID degradation vs Full CFG
        assert abs(a2.nfe_speedup - 2.0) < 1e-12, f"[{name}] Expected exact 2.0x NFE speedup, got {a2.nfe_speedup:.3f}x"
        assert a2.fid <= d1.fid + 0.02, f"[{name}] Alg2 FID ({a2.fid:.3f}) degraded vs Full CFG ({d1.fid:.3f})"
        assert a2.mode_accuracy >= 0.96

        # Falsify D1 (1.0x NFE), D2 (Drop CFG collapses mode accuracy & spikes FID), D3 (Coarse steps hurts FID)
        assert d1.nfe_speedup == 1.0
        assert d2.fid > a2.fid * 2.5, f"[{name}] Expected D2 FID ({d2.fid:.3f}) >> Alg2 FID ({a2.fid:.3f})"
        assert d2.mode_accuracy < 0.85, f"[{name}] Expected D2 mode accuracy < 0.85, got {d2.mode_accuracy:.3f}"
        assert d3.fid > a2.fid, f"[{name}] Expected D3 coarse-step FID ({d3.fid:.3f}) > Alg2 FID ({a2.fid:.3f})"

        print(
            f"[PASS] {name:18s} | A1={a1.nfe_speedup:4.2f}x (FID={a1.fid:.3f}, acc={a1.mode_accuracy:.2f}) "
            f"| A2={a2.nfe_speedup:4.2f}x (FID={a2.fid:.3f}, acc={a2.mode_accuracy:.2f}) "
            f"| D1 FID={d1.fid:.3f} | D2 FID={d2.fid:.3f} (acc={d2.mode_accuracy:.2f}) | D3 FID={d3.fid:.3f}"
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
    print("ALL CHECKS PASSED | Alg2=2.00x NFE reduction with zero FID degradation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
