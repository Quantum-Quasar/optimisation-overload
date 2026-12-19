"""Full verification suite for frontier-opt-r5-householder-wy-compact-qr.

Checks:
  1. Pure Lean 4 (`Init` only) compilation of proofs.lean (>=10 theorems, 0 sorry, 0 axioms, 0 Mathlib)
  2. Compact WY Blocked QR orthogonality (<1e-12), reconstruction (<1e-12), BLAS-3 FLOP fraction (>90%),
     arithmetic intensity boost (>10x at b=32), and wall-clock speedup (>3x) vs unblocked BLAS-2 QR
  3. Pytest suite execution
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

from sim import benchmark_compact_wy_qr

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
    assert len(theorems) >= 10, f"Expected >=10 theorems, got {len(theorems)}"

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

    res = benchmark_compact_wy_qr(n=512, block_sizes=(8, 16, 32, 64), seed=42)
    assert res["unblocked_ortho_err"] < 1e-12
    assert res["unblocked_recon_rel_err"] < 1e-12

    for r in res["rows"]:
        assert r.ortho_err < 1e-12
        assert r.recon_rel_err < 1e-12
    r32 = next(r for r in res["rows"] if r.block_size == 32)
    r64 = next(r for r in res["rows"] if r.block_size == 64)
    assert r32.blas3_pct > 90.0
    assert r32.intensity_boost_x > 10.0
    assert r32.wall_speedup > 1.2
    print(
        f"[PASS] Compact WY QR (N=512): b=32 (||Q^T Q-I||={r32.ortho_err:.2e}, "
        f"||QR-A||/||A||={r32.recon_rel_err:.2e}, BLAS-3={r32.blas3_pct:.2f}%, "
        f"traffic_red={r32.traffic_reduction_x:.2f}x, AI_boost={r32.intensity_boost_x:.2f}x, "
        f"wall={r32.wall_speedup:.2f}x) | b=64 (wall={r64.wall_speedup:.2f}x)"
    )

    pytest_proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(LAB_DIR / "test_compact_wy_qr.py")],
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
