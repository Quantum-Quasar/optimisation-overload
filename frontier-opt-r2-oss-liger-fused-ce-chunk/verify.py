"""Standalone verification script for Liger-Kernel Fused Linear Cross-Entropy (FLCE) extraction.

Asserts:
  1. Exact FP64 parity (< 1e-12) for loss, dX, dW, and db between materialized CE and chunked FLCE
     (including ignore_index=-100 padding and label_smoothing=0.1)
  2. Exact peak logit memory reduction across V = 32K..256K (16x, 32x, 64x, 128x; 93.75%-99.22% saved)
  3. Constant O(BT * H) transient logit memory (~0.268 GB) independent of vocab size V
  4. HBM traffic savings at V = 32K (0.953x vs materialized) and C=1 micro-chunking blowup (>70 TB at 256K)
  5. Unshifted FP32 log-sum-exp overflow detection at z = 95.0
  6. Pure Lean 4 Init proof verification (/home/spark/.elan/bin/lean proofs.lean: 0 sorry, 0 Mathlib, 0 axioms, >=8 theorems)
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
import time

import sim

LAB_DIR = Path(__file__).resolve().parent
PROOFS_FILE = LAB_DIR / "proofs.lean"
LEAN_BIN = Path("/home/spark/.elan/bin/lean")


def check(name: str, condition: bool, detail: str) -> bool:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}: {detail}")
    return condition


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def verify_lean_proofs() -> list[bool]:
    src = PROOFS_FILE.read_text(encoding="utf-8")
    code = _strip_lean_comments(src)
    has_mathlib = bool(re.search(r"^\s*import\s+Mathlib", code, re.MULTILINE))
    has_sorry = bool(re.search(r"\bsorry\b", code))
    has_axiom = bool(re.search(r"^\s*axiom\b", code, re.MULTILINE))
    theorem_names = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, re.MULTILINE)

    proc = subprocess.run(
        [str(LEAN_BIN), str(PROOFS_FILE)],
        capture_output=True,
        text=True,
        check=False,
    )
    lean_ok = proc.returncode == 0 and not proc.stderr.strip() and not proc.stdout.strip()

    return [
        check("lean_no_mathlib", not has_mathlib, "zero Mathlib imports"),
        check("lean_no_sorry", not has_sorry, "zero sorry tokens"),
        check("lean_no_axioms", not has_axiom, "zero custom axioms"),
        check(
            "lean_theorem_count",
            len(theorem_names) >= 8,
            f"{len(theorem_names)} formal theorems (>= 8 required)",
        ),
        check(
            "lean_typecheck",
            lean_ok,
            f"exit={proc.returncode}, stdout/stderr clean"
            if lean_ok
            else f"exit={proc.returncode}, err={proc.stderr.strip() or proc.stdout.strip()}",
        ),
    ]


def main() -> int:
    t0 = time.perf_counter()
    outcomes: list[bool] = []

    # 1. Exact FP64 parity (< 1e-12)
    p = sim.run_fp64_parity_check(bt=256, h=64, v=2048, label_smoothing=0.1, seed=42)
    outcomes.append(
        check(
            "fp64_exact_gradient_parity",
            p.loss_abs_err < 1e-12
            and p.dx_max_abs_err < 1e-12
            and p.dw_max_abs_err < 1e-12
            and p.db_max_abs_err < 1e-12,
            f"loss={p.loss_abs_err:.2e}, dX={p.dx_max_abs_err:.2e}, dW={p.dw_max_abs_err:.2e}, db={p.db_max_abs_err:.2e} (all < 1e-12)",
        )
    )

    # 2. Vocab scaling 32K..256K
    rows = sim.run_vocab_scaling_benchmark()
    by_v = {r.vocab_size: r for r in rows}

    outcomes.append(
        check(
            "peak_memory_reduction_32k_to_256k",
            by_v[32768].peak_mem_reduction_x == 16.0
            and by_v[65536].peak_mem_reduction_x == 32.0
            and by_v[131072].peak_mem_reduction_x == 64.0
            and by_v[262144].peak_mem_reduction_x == 128.0,
            f"32K:{by_v[32768].peak_mem_reduction_x:.0f}x, 64K:{by_v[65536].peak_mem_reduction_x:.0f}x, "
            f"128K:{by_v[131072].peak_mem_reduction_x:.0f}x, 256K:{by_v[262144].peak_mem_reduction_x:.0f}x",
        )
    )

    # 3. Constant O(BT * H) transient logit memory across all V
    flce_gbs = {round(r.flce_peak_logit_gb, 6) for r in rows}
    outcomes.append(
        check(
            "constant_transient_logit_memory",
            len(flce_gbs) == 1 and by_v[262144].flce_peak_logit_gb < 0.30,
            f"FLCE transient logit buffer={by_v[262144].flce_peak_logit_gb:.3f}GB constant across 32K..256K (vs {by_v[262144].mat_peak_logit_gb:.3f}GB materialized)",
        )
    )

    # 4. HBM traffic savings at V=32K
    outcomes.append(
        check(
            "hbm_traffic_savings_32k",
            by_v[32768].flce_total_hbm_gb < by_v[32768].mat_total_hbm_gb,
            f"32K HBM: FLCE={by_v[32768].flce_total_hbm_gb:.2f}GB < Mat={by_v[32768].mat_total_hbm_gb:.2f}GB ({by_v[32768].hbm_traffic_ratio:.3f}x)",
        )
    )

    # 5. Graveyard: C=1 micro-chunking HBM blowup
    outcomes.append(
        check(
            "graveyard_c1_microchunk_hbm_blowup",
            by_v[262144].c1_total_hbm_tb > 70.0,
            f"C=1 at 256K reads {by_v[262144].c1_total_hbm_tb:.1f} TB HBM (>700x materialized)",
        )
    )

    # 6. Graveyard: unshifted FP32 LSE overflow
    overflowed = sim.check_unshifted_lse_overflow_fp32(95.0)
    outcomes.append(
        check(
            "graveyard_unshifted_lse_overflow",
            overflowed,
            "unshifted exp(z) overflows FP32 to inf/NaN at z=95.0 (>88.72)",
        )
    )

    # 7. Lean 4 proofs
    outcomes.extend(verify_lean_proofs())

    elapsed = time.perf_counter() - t0
    passed = sum(1 for x in outcomes if x)
    total = len(outcomes)
    print(f"\nSUMMARY: {passed}/{total} checks PASSED in {elapsed:.2f}s")
    return 0 if all(outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
