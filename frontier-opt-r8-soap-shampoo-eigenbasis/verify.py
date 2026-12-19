"""Standalone verification script for frontier-opt-r8-soap-shampoo-eigenbasis.

Verifies:
  1. Pure Lean 4 Init compilation of proofs.lean (0 sorry, 0 Mathlib, 0 custom axiom, >=12 theorems)
  2. Exact basis orthogonality (||Q^T Q - I||_max < 1e-12)
  3. Exact Frobenius invariance (| ||Q_L^T G Q_R||_F - ||G||_F | < 1e-12)
  4. Exact Kronecker-rotated preconditioning equivalence (< 1e-12)
  5. QR subspace iteration convergence to true eigenvalues/eigenspace
  6. Convergence speedup of SOAP over AdamW on rotated ill-conditioned curvature (64x64 & 128x128)
  7. Wall-clock speedup of SOAP over naive per-step Shampoo (64x64 & 128x128)
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from sim import (
    check_frobenius_invariance,
    check_kronecker_precond_equivalence,
    check_orthogonality_error,
    random_orthogonal,
    run_rotated_mlp_benchmark,
    run_rotated_quadratic_benchmark,
    verify_qr_power_iteration_convergence,
)

LAB_DIR = Path(__file__).resolve().parent
LEAN_BIN = Path("/home/spark/.elan/bin/lean")


def _strip_lean_comments(src: str) -> str:
    # Remove nested /- ... -/ block comments and -- line comments
    out = []
    i = 0
    depth = 0
    n = len(src)
    while i < n:
        if depth == 0 and src[i : i + 2] == "--":
            while i < n and src[i] != "\n":
                i += 1
        elif src[i : i + 2] == "/-":
            depth += 1
            i += 2
        elif depth > 0 and src[i : i + 2] == "-/":
            depth -= 1
            i += 2
        else:
            if depth == 0:
                out.append(src[i])
            i += 1
    return "".join(out)


def verify_lean_proofs() -> None:
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    raw = proofs_path.read_text(encoding="utf-8")
    code = _strip_lean_comments(raw)

    assert not re.search(r"\bsorry\b", code), "Found `sorry` in proofs.lean"
    assert not re.search(r"\bimport\s+Mathlib\b", code), "Found `import Mathlib` in proofs.lean"
    assert not re.search(r"^\s*axiom\b", code, re.MULTILINE), "Found custom `axiom` in proofs.lean"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, re.MULTILINE)
    assert len(theorems) >= 12, f"Expected >= 12 public theorems, found {len(theorems)}"

    res = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Lean compilation failed:\n{res.stdout}\n{res.stderr}"
    print(f"[PASS] Lean 4 proofs compiled cleanly ({len(theorems)} public theorems, 0 sorry/Mathlib/axiom)")


def verify_algebraic_invariants() -> None:
    rng = np.random.default_rng(2026)
    for m, n in [(64, 64), (128, 128), (64, 96)]:
        Q_L = random_orthogonal(m, rng)
        Q_R = random_orthogonal(n, rng)
        G = rng.standard_normal((m, n))
        d_L = rng.uniform(0.05, 5.0, m)
        d_R = rng.uniform(0.05, 5.0, n)

        ortho_L = check_orthogonality_error(Q_L)
        ortho_R = check_orthogonality_error(Q_R)
        frob_err = check_frobenius_invariance(Q_L, Q_R, G)
        kron_err = check_kronecker_precond_equivalence(Q_L, Q_R, d_L, d_R, G)

        assert ortho_L < 1e-12, f"Q_L orthogonality error too high: {ortho_L}"
        assert ortho_R < 1e-12, f"Q_R orthogonality error too high: {ortho_R}"
        assert frob_err < 1e-12, f"Frobenius invariance error too high: {frob_err}"
        assert kron_err < 1e-12, f"Kronecker equivalence error too high: {kron_err}"

    qr_stats = verify_qr_power_iteration_convergence(d=32, n_iters=40, seed=7)
    assert qr_stats["eigval_rel_err"] < 1e-4, f"QR eigval err too high: {qr_stats}"
    assert qr_stats["off_diag_ratio"] < 1e-3, f"QR off-diag ratio too high: {qr_stats}"
    assert qr_stats["ortho_err"] < 1e-12, f"QR ortho err too high: {qr_stats}"
    print(
        f"[PASS] Algebraic & QR invariants verified "
        f"(frob_err<1e-12, kron_err<1e-12, qr_eig_err={qr_stats['eigval_rel_err']:.2e})"
    )


def verify_benchmarks() -> None:
    # 1. Rotated ill-conditioned quadratic (64x64)
    q64 = run_rotated_quadratic_benchmark(m=64, n=64, steps=200, precondition_frequency=10, seed=42)
    adam64 = q64["AdamW"]
    shampoo64 = q64["Shampoo-PerStep"]
    soap64 = q64["SOAP-T10"]

    assert soap64.max_ortho_err < 1e-12, f"SOAP-64 ortho err: {soap64.max_ortho_err}"
    assert soap64.iters_to_target is not None and adam64.iters_to_target is not None
    assert soap64.iters_to_target < adam64.iters_to_target, (
        f"SOAP-64 iters ({soap64.iters_to_target}) not < AdamW ({adam64.iters_to_target})"
    )
    assert soap64.final_loss < adam64.final_loss * 0.25, (
        f"SOAP-64 final loss ({soap64.final_loss:.3e}) not << AdamW ({adam64.final_loss:.3e})"
    )
    speedup_q64 = shampoo64.wall_time_s / soap64.wall_time_s
    assert speedup_q64 > 1.5, f"SOAP-64 speedup vs Shampoo too low: {speedup_q64:.2f}x"
    assert soap64.eigh_calls < shampoo64.eigh_calls // 10
    print(
        f"[PASS] Quadratic 64x64: SOAP iters={soap64.iters_to_target} vs AdamW={adam64.iters_to_target} "
        f"({adam64.iters_to_target / soap64.iters_to_target:.2f}x fewer), "
        f"wall-clock speedup vs Shampoo={speedup_q64:.2f}x, ortho_err={soap64.max_ortho_err:.2e}"
    )

    # 2. Rotated ill-conditioned quadratic (128x128)
    q128 = run_rotated_quadratic_benchmark(m=128, n=128, steps=160, precondition_frequency=10, seed=42)
    adam128 = q128["AdamW"]
    shampoo128 = q128["Shampoo-PerStep"]
    soap128 = q128["SOAP-T10"]

    assert soap128.max_ortho_err < 1e-12
    assert soap128.iters_to_target is not None and adam128.iters_to_target is not None
    assert soap128.iters_to_target < adam128.iters_to_target
    assert soap128.final_loss < adam128.final_loss * 0.5
    speedup_q128 = shampoo128.wall_time_s / soap128.wall_time_s
    assert speedup_q128 > 1.4, f"SOAP-128 speedup vs Shampoo too low: {speedup_q128:.2f}x"
    print(
        f"[PASS] Quadratic 128x128: SOAP iters={soap128.iters_to_target} vs AdamW={adam128.iters_to_target} "
        f"({adam128.iters_to_target / soap128.iters_to_target:.2f}x fewer), "
        f"wall-clock speedup vs Shampoo={speedup_q128:.2f}x, ortho_err={soap128.max_ortho_err:.2e}"
    )

    # 3. Rotated 2-layer MLP (64x64)
    mlp64 = run_rotated_mlp_benchmark(d=64, batch_size=128, steps=160, precondition_frequency=10, seed=123)
    m_adam64 = mlp64["AdamW"]
    m_shampoo64 = mlp64["Shampoo-PerStep"]
    m_soap64 = mlp64["SOAP-T10"]

    assert m_soap64.max_ortho_err < 1e-12
    assert m_soap64.iters_to_target is not None and m_adam64.iters_to_target is not None
    assert m_soap64.iters_to_target < m_adam64.iters_to_target
    assert m_soap64.final_loss < m_adam64.final_loss * 0.25
    speedup_mlp64 = m_shampoo64.wall_time_s / m_soap64.wall_time_s
    assert speedup_mlp64 > 1.5, f"SOAP MLP-64 speedup vs Shampoo too low: {speedup_mlp64:.2f}x"
    print(
        f"[PASS] 2-Layer MLP 64x64: SOAP iters={m_soap64.iters_to_target} vs AdamW={m_adam64.iters_to_target} "
        f"({m_adam64.iters_to_target / m_soap64.iters_to_target:.2f}x fewer), "
        f"loss_ratio={m_adam64.final_loss / m_soap64.final_loss:.2f}x lower, "
        f"wall-clock speedup vs Shampoo={speedup_mlp64:.2f}x"
    )

    # 4. Rotated 2-layer MLP (128x128)
    mlp128 = run_rotated_mlp_benchmark(d=128, batch_size=128, steps=120, precondition_frequency=10, seed=123)
    m_adam128 = mlp128["AdamW"]
    m_shampoo128 = mlp128["Shampoo-PerStep"]
    m_soap128 = mlp128["SOAP-T10"]

    assert m_soap128.max_ortho_err < 1e-12
    assert m_soap128.iters_to_target is not None and m_adam128.iters_to_target is not None
    assert m_soap128.iters_to_target < m_adam128.iters_to_target
    assert m_soap128.final_loss < m_adam128.final_loss * 0.25
    speedup_mlp128 = m_shampoo128.wall_time_s / m_soap128.wall_time_s
    assert speedup_mlp128 > 1.5, f"SOAP MLP-128 speedup vs Shampoo too low: {speedup_mlp128:.2f}x"
    print(
        f"[PASS] 2-Layer MLP 128x128: SOAP iters={m_soap128.iters_to_target} vs AdamW={m_adam128.iters_to_target} "
        f"({m_adam128.iters_to_target / m_soap128.iters_to_target:.2f}x fewer), "
        f"loss_ratio={m_adam128.final_loss / m_soap128.final_loss:.2f}x lower, "
        f"wall-clock speedup vs Shampoo={speedup_mlp128:.2f}x"
    )


def main() -> int:
    t0 = time.perf_counter()
    verify_lean_proofs()
    verify_algebraic_invariants()
    verify_benchmarks()
    print(f"\nALL VERIFICATION CHECKS PASSED in {time.perf_counter() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
