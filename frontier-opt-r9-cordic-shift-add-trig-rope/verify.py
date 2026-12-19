"""Standalone verification suite for frontier-opt-r9-cordic-shift-add-trig-rope.

Checks:
  1. Pure Lean 4 (`Init` only) compilation of proofs.lean (>=12 theorems, 0 sorry, 0 axioms, 0 Mathlib)
  2. Exact RoPE rotation accuracy (<1e-7 RMSE at 24 iters, <1e-12 RMSE at 40 iters) on seq=1024, d=128
  3. Relative-position inner-product invariance, norm preservation after K_n gain compensation,
     FFT-1024 twiddle accuracy, and 0 loop multipliers (vs 262,144 standard RoPE multipliers)
  4. Pytest suite execution
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

from sim import run_cordic_rope_benchmark

LAB_DIR = pathlib.Path(__file__).resolve().parent


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def verify_lean() -> int:
    lean_path = LAB_DIR / "proofs.lean"
    code = _strip_lean_comments(lean_path.read_text(encoding="utf-8"))
    assert "import Mathlib" not in code, "Mathlib import forbidden"
    assert re.search(r"\bsorry\b", code) is None, "sorry forbidden"
    assert re.search(r"\baxiom\b", code) is None, "custom axiom forbidden"
    theorems = re.findall(r"^\s*theorem\s+\w+", code, flags=re.MULTILINE)
    assert len(theorems) >= 12, f"Expected >=12 theorems, got {len(theorems)}"

    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(lean_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def main() -> int:
    t0 = time.perf_counter()

    n_theorems = verify_lean()
    print(f"[PASS] Lean 4 pure Init verification ({n_theorems} theorems, 0 sorry, 0 axioms)")

    s = run_cordic_rope_benchmark(seq_len=1024, head_dim=128, seed=42)
    assert s.cordic_loop_mults == 0
    assert s.rope_rmse_24 < 1e-7
    assert s.rope_rmse_40 < 1e-12
    assert s.fixed_rmse_24 < 1e-7
    assert s.fixed_rmse_40 < 1e-12
    assert s.rel_pos_invariance_err < 1e-11
    assert s.norm_preservation_err < 1e-13
    assert s.fft_twiddle_rmse_40 < 1e-12
    assert s.vectoring_mag_err < 1e-13 and s.vectoring_ang_err < 1e-11

    print(
        f"[PASS] CORDIC RoPE (seq={s.seq_len}, d={s.head_dim}): "
        f"24-iter RMSE={s.rope_rmse_24:.3e}, 40-iter RMSE={s.rope_rmse_40:.3e}, "
        f"fixed-pt int64 (24/40)={s.fixed_rmse_24:.3e}/{s.fixed_rmse_40:.3e}"
    )
    print(
        f"[PASS] Invariants & Hardware: rel_pos_err={s.rel_pos_invariance_err:.3e}, "
        f"norm_err={s.norm_preservation_err:.3e}, FFT-1024 RMSE={s.fft_twiddle_rmse_40:.3e}, "
        f"loop_mults={s.cordic_loop_mults} (vs {s.standard_rope_mults:,} std RoPE)"
    )

    pytest_proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(LAB_DIR / "test_cordic_rope.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert pytest_proc.returncode == 0, f"pytest failed:\n{pytest_proc.stdout}\n{pytest_proc.stderr}"
    print(f"[PASS] Pytest: {pytest_proc.stdout.strip()}")

    elapsed = time.perf_counter() - t0
    print(f"\nALL CHECKS PASSED in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
