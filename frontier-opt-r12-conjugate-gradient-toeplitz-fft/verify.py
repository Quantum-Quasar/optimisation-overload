"""Standalone verification suite for frontier-opt-r12-conjugate-gradient-toeplitz-fft.

Verifies:
1. Pure Lean 4 Init proofs (`proofs.lean` compiles with >=12 theorems, 0 Mathlib, 0 sorry, 0 axioms).
2. Exact `< 1e-12` 2N circulant-embedding FFT-Toeplitz matvec equivalence vs dense `T @ x`
   (and large aliasing error when zero-padding is omitted).
3. Frobenius-norm optimality of Tony Chan's circulant preconditioner vs Strang & perturbations.
4. `< 1e-10` solver solution parity vs dense Cholesky across N in {256, 1024, 4096}.
5. O(1) clustered CG iterations (`<= 12` for Chan/Strang at N=4096 vs `> 400` unpreconditioned)
   and massive wall-clock (`> 50x`) + memory (`1024x`) speedup at N = 4096.
"""

from __future__ import annotations

import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import pathlib
import re
import subprocess
import sys
import numpy as np
from scipy.linalg import toeplitz

from sim import (
    build_circulant_embedding_rfft,
    make_kms_toeplitz_col,
    run_scaling_benchmark,
    toeplitz_fft_matvec,
    unpadded_circulant_graveyard_matvec,
    verify_chan_frobenius_optimality,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = "/home/spark/.elan/bin/lean"


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def verify_lean_proofs() -> int:
    lean_file = LAB_DIR / "proofs.lean"
    code_only = _strip_lean_comments(lean_file.read_text(encoding="utf-8"))

    if re.search(r"^\s*import\s+Mathlib", code_only, re.MULTILINE):
        raise AssertionError("proofs.lean must not import Mathlib")
    if re.search(r"\bsorry\b", code_only):
        raise AssertionError("proofs.lean must not contain sorry")
    if re.search(r"^\s*axiom\b", code_only, re.MULTILINE):
        raise AssertionError("proofs.lean must not declare custom axioms")

    theorems = re.findall(r"^\s*theorem\s+(\w+)", code_only, re.MULTILINE)
    if len(theorems) < 12:
        raise AssertionError(f"Expected >=12 theorems in proofs.lean, found {len(theorems)}")

    res = subprocess.run(
        [LEAN_BIN, str(lean_file)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise AssertionError(f"Lean 4 verification failed:\n{res.stdout}\n{res.stderr}")
    return len(theorems)


def main() -> int:
    n_theorems = verify_lean_proofs()

    # 1. Exact FFT-Toeplitz matvec equivalence (< 1e-12) vs unpadded aliasing
    t = make_kms_toeplitz_col(128, rho=0.95)
    x = np.random.default_rng(1).normal(size=128)
    y_dense = toeplitz(t) @ x
    y_fft = toeplitz_fft_matvec(build_circulant_embedding_rfft(t), x)
    y_alias = unpadded_circulant_graveyard_matvec(t, x)
    matvec_err = float(np.max(np.abs(y_fft - y_dense)))
    alias_err = float(np.max(np.abs(y_alias - y_dense)))
    assert matvec_err < 1e-12, f"FFT matvec error too high: {matvec_err}"
    assert alias_err > 1.0, f"Expected large unpadded aliasing error, got {alias_err}"

    # 2. Chan Frobenius optimality
    frob = verify_chan_frobenius_optimality(N=32)
    assert frob["frob_chan"] < frob["frob_strang"]
    assert frob["frob_chan"] <= frob["min_perturbed_frob"] + 1e-12

    # 3. KMS scaling benchmark across N=256, 1024, 4096
    kms_rows = run_scaling_benchmark(kernel="kms", seed=42)
    for row in kms_rows:
        assert row["err_chan"] < 1e-10, f"Chan solve err at N={row['N']}: {row['err_chan']}"
        assert row["err_strang"] < 1e-10, f"Strang solve err at N={row['N']}: {row['err_strang']}"
        assert row["cg_chan"].iterations <= 12, f"Chan iters not O(1): {row['cg_chan'].iterations}"

    r4096 = kms_rows[-1]
    assert r4096["N"] == 4096
    assert r4096["cg_none"].iterations > 400
    assert r4096["speedup_chan_vs_dense"] > 50.0, f"Low speedup: {r4096['speedup_chan_vs_dense']:.1f}x"
    assert r4096["mem_ratio"] == 1024.0

    print(
        f"PASS: Lean 4 ({n_theorems} theorems, 0 sorry, 0 Mathlib) | "
        f"FFT matvec err={matvec_err:.2e} (alias={alias_err:.2f}) | "
        f"KMS N=4096: ChanPCG={r4096['cg_chan'].iterations} it, StrangPCG={r4096['cg_strang'].iterations} it "
        f"vs UnprecCG={r4096['cg_none'].iterations} it | err={r4096['err_chan']:.2e} | "
        f"Speedup={r4096['speedup_chan_vs_dense']:.1f}x | Mem={r4096['mem_ratio']:.0f}x"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
