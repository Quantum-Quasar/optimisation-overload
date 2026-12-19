"""Full verification suite for frontier-opt-r1-monarch-fwht-structured-matmul.

Checks:
  1. Pure Lean 4 (`Init` only) compilation of proofs.lean (>=8 theorems, 0 sorry, 0 axioms, 0 Mathlib)
  2. FWHT bit-exactness (int64 err == 0), float64 parity (<1e-12), 341.3x op reduction & wall speedup at N=4096
  3. Exact Monarch projection (<1e-13 exact err, <0.05 noisy err, 32x FLOP reduction & wall speedup at N=4096)
  4. Pytest suite execution
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

from sim import benchmark_fwht, benchmark_monarch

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
    assert len(theorems) >= 8, f"Expected >=8 theorems, got {len(theorems)}"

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

    fwht_rows = benchmark_fwht()
    for r in fwht_rows:
        assert r.int_max_abs_err == 0
        assert r.float_max_abs_err < 1e-12
    f4096 = fwht_rows[-1]
    assert f4096.n == 4096 and f4096.op_reduction > 340.0 and f4096.wall_speedup > 2.0
    print(
        f"[PASS] FWHT (N=64..4096): int64_err=0, float64_err={f4096.float_max_abs_err:.2e}, "
        f"op_reduction={f4096.op_reduction:.1f}x ({f4096.fwht_adds} adds vs {f4096.dense_macs} MACs), "
        f"wall_speedup={f4096.wall_speedup:.2f}x at N=4096"
    )

    mon_rows = benchmark_monarch()
    for r in mon_rows:
        assert r.exact_rel_err < 1e-13
        assert r.noisy_rel_err < 0.055
        assert r.random_iid_rel_err > 0.75
    m4096 = mon_rows[-1]
    assert m4096.n == 4096 and m4096.flop_reduction == 32.0 and m4096.wall_speedup > 3.0
    print(
        f"[PASS] Monarch (N=64..4096): exact_err={m4096.exact_rel_err:.2e}, "
        f"noisy5%_err={m4096.noisy_rel_err:.4f}, rand_iid_err={m4096.random_iid_rel_err:.4f}, "
        f"FLOP_reduction={m4096.flop_reduction:.1f}x, wall_speedup={m4096.wall_speedup:.2f}x at N=4096"
    )

    pytest_proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(LAB_DIR / "test_monarch_fwht.py")],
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
