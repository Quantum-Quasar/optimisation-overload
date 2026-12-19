"""Standalone verification script for `frontier-opt-r12-fft-bluestein-chirp-z-arbitrary`.

Asserts:
1. `proofs.lean` compiles cleanly via `/home/spark/.elan/bin/lean`, uses pure Lean 4 `Init` only
   (no `Mathlib`, no `sorry`, no custom `axiom`), and contains >= 12 public theorems.
2. Exact `< 1e-10` numerical equivalence of `bluestein_dft` against both `naive_dft` and `np.fft.fft`
   on prime lengths (`257, 509, 1009, 2003`) and composite/power-of-2 lengths (`15, 64, 105, 300`).
3. Exact Parseval energy conservation (`rel_err < 1e-12`).
4. Exact inverse round-trip `bluestein_idft(bluestein_dft(x)) == x` (`max_err < 1e-12`).
5. Massive FLOP (>20x at N=1009, >40x at N=2003) and wall-clock speedup over `O(N^2)` naive DFT.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import numpy as np

from sim import (
    bluestein_czt,
    bluestein_dft,
    bluestein_idft,
    naive_dft,
    next_pow2_bluestein,
    run_benchmark_suite,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


def verify_lean_proofs() -> int:
    proofs_path = LAB_DIR / "proofs.lean"
    text = proofs_path.read_text(encoding="utf-8")
    assert "import Mathlib" not in text, "Mathlib import forbidden"
    assert not re.search(r"\bsorry\b", text), "`sorry` forbidden in proofs.lean"
    assert not re.search(r"^\s*axiom\b", text, re.MULTILINE), "custom `axiom` forbidden"

    public_theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", text, re.MULTILINE)
    assert len(public_theorems) >= 12, f"Expected >= 12 theorems, got {len(public_theorems)}"

    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(public_theorems)


def verify_composite_and_czt_spiral() -> None:
    rng = np.random.default_rng(77)
    for N in (1, 7, 15, 64, 105, 300):
        x = rng.standard_normal(N) + 1.0j * rng.standard_normal(N)
        X_blu = bluestein_dft(x)
        X_ref = naive_dft(x)
        X_np = np.fft.fft(x)
        assert float(np.max(np.abs(X_blu - X_ref))) < 1e-10
        assert float(np.max(np.abs(X_blu - X_np))) < 1e-10
        assert float(np.max(np.abs(bluestein_idft(X_blu) - x))) < 1e-12
        e_t = float(np.sum(np.abs(x) ** 2))
        e_f = float(np.sum(np.abs(X_blu) ** 2)) / float(N)
        assert abs(e_f - e_t) / e_t < 1e-12

    # General spiral CZT check against direct definition
    N, M_out = 73, 41
    x = rng.standard_normal(N) + 1.0j * rng.standard_normal(N)
    A = 0.98 * np.exp(1.0j * 0.3)
    W = 0.9995 * np.exp(-1.0j * 0.07)
    czt_fast = bluestein_czt(x, M_out=M_out, W=W, A=A)
    n = np.arange(N, dtype=np.float64)
    k = np.arange(M_out, dtype=np.float64)[:, None]
    czt_direct = ((A ** (-n[None, :])) * (W ** (k * n[None, :]))) @ x
    assert float(np.max(np.abs(czt_fast - czt_direct))) < 1e-10


def verify_prime_benchmarks() -> None:
    rows = run_benchmark_suite((257, 509, 1009, 2003))
    for r in rows:
        M = next_pow2_bluestein(r.N)
        assert 2 * r.N - 1 <= M < 4 * r.N
        assert r.err_vs_naive < 1e-10
        assert r.err_vs_npfft < 1e-10
        assert r.roundtrip_err < 1e-12
        assert r.parseval_rel_err < 1e-12

    by_n = {r.N: r for r in rows}
    assert by_n[1009].flop_speedup > 20.0
    assert by_n[2003].flop_speedup > 40.0
    assert by_n[1009].wall_speedup > 10.0
    assert by_n[2003].wall_speedup > 10.0


def main() -> int:
    n_theorems = verify_lean_proofs()
    verify_composite_and_czt_spiral()
    verify_prime_benchmarks()
    print(f"[PASS] All Bluestein Chirp-Z verification checks succeeded ({n_theorems} Lean 4 theorems verified).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
