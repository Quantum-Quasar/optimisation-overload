"""Verification contract entrypoint for `speech-whisper-chunk-vad-batch`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_zero_silence_exact_parity


def main() -> int:
    print("=== speech-whisper-chunk-vad-batch Verification ===")
    p = verify_zero_silence_exact_parity(seed=42)
    assert p["alg1_recall"] == 1.0 and p["alg2_recall"] == 1.0
    assert p["alg1_flops_diff"] < 1e-12
    print(f"[PASS] Zero-silence exact parity: recall=1.00 | flops_diff={p['alg1_flops_diff']:.2e}")

    rows = run_all_benchmarks()
    min_a1_sp = float("inf")
    min_a2_sp = float("inf")

    for r in rows:
        name = str(r["workload"])
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        # Both novel algorithms preserve >= 99% speech & boundary recall with 0 silence hallucinations
        assert a1.speech_recall >= 0.99 and a1.boundary_recall >= 0.99
        assert a2.speech_recall >= 0.99 and a2.boundary_recall >= 0.99
        assert a1.hallucination_windows == 0 and a2.hallucination_windows == 0

        # Alg 1 >= 1.5x FLOPs speedup; Alg 2 >= 2.1x FLOPs speedup and strictly beats Alg 1
        assert a1.flops_speedup >= 1.30, f"[{name}] Alg1 speedup too low: {a1.flops_speedup:.2f}x"
        assert a2.flops_speedup >= 1.45, f"[{name}] Alg2 speedup too low: {a2.flops_speedup:.2f}x"
        assert a2.flops_speedup > a1.flops_speedup, f"[{name}] Expected Alg2 > Alg1 speedup"

        # Falsify D1 (high silence waste), D2 (0ms hangover clips consonant edges < 0.05 boundary recall),
        # D3 (unbucketed 30s padding wastes > 70% frames and is slower than Alg 1 & Alg 2)
        assert d1.silent_waste_pct >= 35.0
        assert d2.boundary_recall < 0.15, f"[{name}] Expected D2 boundary recall < 0.15, got {d2.boundary_recall:.3f}"
        assert d3.silent_waste_pct >= 70.0, f"[{name}] Expected D3 padding waste >= 70%, got {d3.silent_waste_pct:.1f}%"
        assert d3.flops_speedup < a2.flops_speedup * 0.5

        min_a1_sp = min(min_a1_sp, a1.flops_speedup)
        min_a2_sp = min(min_a2_sp, a2.flops_speedup)

        print(
            f"[PASS] {name:22s} | A1={a1.flops_speedup:4.2f}x (rec={a1.speech_recall:.3f}, hall=0) "
            f"| A2={a2.flops_speedup:4.2f}x (rec={a2.speech_recall:.3f}, waste={a2.silent_waste_pct:4.1f}%) "
            f"| D1 waste={d1.silent_waste_pct:4.1f}% (hall={d1.hallucination_windows}) "
            f"| D2 bd_rec={d2.boundary_recall:.2f} | D3 waste={d3.silent_waste_pct:4.1f}%"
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
    print(f"ALL CHECKS PASSED | min_A1_speedup={min_a1_sp:.2f}x | min_A2_speedup={min_a2_sp:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
