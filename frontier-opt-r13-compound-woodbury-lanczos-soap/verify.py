"""Standalone verification script for Compounded GaLore + Block-Lanczos + Woodbury Super-Optimizer."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from sim import (
    block_lanczos_top_r,
    eval_loss_and_grad,
    galore_project_and_back,
    make_correlated_problem,
    run_benchmarks,
    woodbury_apply_right,
    woodbury_inverse_matrix,
)

LAB_DIR = Path(__file__).resolve().parent
LEAN_BIN = Path("/home/spark/.elan/bin/lean")


def strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def check(name: str, cond: bool, detail: str) -> bool:
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}: {detail}")
    return cond


def main() -> int:
    passed = True

    # 1. Lean 4 pure-core hygiene & compilation
    proofs_path = LAB_DIR / "proofs.lean"
    clean_lean = strip_lean_comments(proofs_path.read_text(encoding="utf-8"))
    theorem_count = len(re.findall(r"\btheorem\s+[A-Za-z0-9_']+", clean_lean))
    has_sorry = bool(re.search(r"\bsorry\b", clean_lean))
    has_axiom = bool(re.search(r"\baxiom\b", clean_lean))
    has_mathlib = bool(re.search(r"\bMathlib\b", clean_lean))
    passed &= check(
        "Lean 4 pure-core hygiene",
        theorem_count >= 14 and not has_sorry and not has_axiom and not has_mathlib,
        f"theorems={theorem_count}, sorry={has_sorry}, axiom={has_axiom}, Mathlib={has_mathlib}",
    )

    lean_proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
    )
    passed &= check(
        "Lean 4 compilation",
        lean_proc.returncode == 0 and not lean_proc.stderr.strip(),
        f"rc={lean_proc.returncode}",
    )

    # 2. Run full 128x128, r=16 compounded benchmark
    out = run_benchmarks(m=128, n=128, r=16, steps=80)
    res_adamw, res_dense, res_galore, res_super = out["optimizers"]

    passed &= check(
        "Woodbury exact inverse parity (< 1e-11)",
        out["woodbury_max_err"] < 1e-11,
        f"max_err={out['woodbury_max_err']:.2e}",
    )

    # Verify matrix-free woodbury_apply_right matches dense inverse application
    rng = np.random.default_rng(7)
    U_t = rng.standard_normal((16, 128))
    X_t = rng.standard_normal((16, 128))
    dense_app = X_t @ np.linalg.inv(0.05 * np.eye(128) + U_t.T @ U_t)
    wb_app = woodbury_apply_right(X_t, 0.05, U_t)
    app_err = float(np.max(np.abs(wb_app - dense_app)) / np.max(np.abs(dense_app)))
    passed &= check(
        "Woodbury matrix-free apply_right parity (< 1e-11)",
        app_err < 1e-11,
        f"max_err={app_err:.2e}",
    )

    passed &= check(
        "Block-Lanczos top-r subspace accuracy & speed",
        out["lanczos_energy_capture"] > 0.99 and out["lanczos_speedup"] > 1.5,
        f"energy_capture={out['lanczos_energy_capture']*100:.3f}%, speedup_vs_svd={out['lanczos_speedup']:.2f}x",
    )

    # 3. GaLore orthogonal projection norm preservation ||P R||_F == ||R||_F
    H_L, H_R, W_star, W0 = make_correlated_problem(128, 128, seed=42)
    _, G0 = eval_loss_and_grad(W0, H_L, H_R, W_star)
    P = block_lanczos_top_r(G0, r=16, n_steps=2, seed=1)
    R, PR = galore_project_and_back(G0, P)
    norm_err = abs(float(np.linalg.norm(PR, "fro")) - float(np.linalg.norm(R, "fro")))
    ortho_err = float(np.max(np.abs(P.T @ P - np.eye(16))))
    passed &= check(
        "GaLore orthogonal projector norm preservation",
        norm_err < 1e-12 and ortho_err < 1e-12,
        f"norm_diff={norm_err:.2e}, ortho_err={ortho_err:.2e}",
    )

    # 4. Compounded memory collapse (> 5x vs AdamW)
    passed &= check(
        "Compounded optimizer memory collapse (> 5x vs AdamW)",
        res_super.memory_compression_vs_adamw > 5.0,
        f"super={res_super.state_floats} floats vs adamw={res_adamw.state_floats} floats "
        f"({res_super.memory_compression_vs_adamw:.2f}x compression)",
    )

    # 5. Convergence beats Full-Rank AdamW and GaLore-Adam (SVD)
    passed &= check(
        "Convergence dominance over AdamW & GaLore-Adam",
        res_super.final_loss < res_adamw.final_loss and res_super.final_loss < res_galore.final_loss,
        f"super={res_super.final_loss:.4e} < adamw={res_adamw.final_loss:.4e} < galore_svd={res_galore.final_loss:.4e}",
    )

    # 6. Wall-clock per-step speedup (> 10x vs Naive Dense 2nd-Order)
    passed &= check(
        "Per-step wall-clock speedup (> 10x vs Naive Dense 2nd-Order)",
        out["super_vs_dense_speedup"] > 10.0,
        f"super={res_super.opt_ms_per_step:.3f}ms/step vs dense={res_dense.opt_ms_per_step:.3f}ms/step "
        f"({out['super_vs_dense_speedup']:.2f}x speedup)",
    )

    print("\nALL VERIFICATION CHECKS PASSED." if passed else "\nVERIFICATION FAILED.")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
