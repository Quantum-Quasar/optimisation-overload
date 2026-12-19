"""Full deterministic verification suite for `adamw-8bit-blockwise-quant-state`.

Checks:
  1. Lean 4 proof compilation (`proofs.lean`, >=8 theorems, 0 sorry, 0 Mathlib, 0 custom axioms).
  2. Exact HBM reduction factors (3.938x-3.992x for 8-bit, 7.758x-7.969x for 4-bit across B=256..2048).
  3. Zero second-moment underflows & near-FP32 convergence (`1.0044x` dense / `1.1277x` sparse at B=256).
  4. Graveyard failure modes: Naive tensor-wise linear INT8 & 4-bit underflow divergence, coarse 4-bit degradation.

Exits 0 on PASS, non-zero on FAIL.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from sim import run_benchmark_sweep  # noqa: E402


def verify_lean() -> tuple[bool, int, str]:
    proofs_path = os.path.join(_DIR, "proofs.lean")
    with open(proofs_path, "r", encoding="utf-8") as f:
        src = f.read()

    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--[^\n]*", "", code_only)
    for pattern, label in (
        (r"\bsorry\b", "sorry"),
        (r"\bimport\s+Mathlib\b", "import Mathlib"),
        (r"^\s*axiom\b", "axiom"),
    ):
        if re.search(pattern, code_only, flags=re.MULTILINE):
            return False, 0, f"Forbidden token in proofs.lean: {label}"

    thm_count = sum(1 for line in code_only.splitlines() if line.lstrip().startswith("theorem "))
    if thm_count < 8:
        return False, thm_count, f"Expected >= 8 theorems, found {thm_count}"

    lean_bin = "/home/spark/.elan/bin/lean"
    if not (os.path.isfile(lean_bin) and os.access(lean_bin, os.X_OK)):
        lean_bin = shutil.which("lean") or ""
    if not lean_bin:
        return False, thm_count, "Lean 4 binary not found"

    proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True, timeout=30, check=False)
    if proc.returncode != 0:
        return False, thm_count, f"Lean failed: {proc.stderr or proc.stdout}"
    return True, thm_count, f"{lean_bin} exited 0 ({thm_count} theorems, 0 sorry, 0 axioms)"


def main() -> int:
    t0 = time.perf_counter()

    # 1. Lean 4 proofs
    lean_ok, thm_count, lean_msg = verify_lean()
    assert lean_ok, lean_msg

    # 2. Optimizer trajectory sweep
    sweep = run_benchmark_sweep()
    dense = { (r.strategy, r.block_size): r for r in sweep["dense_heavy_tail"] }
    sparse = { (r.strategy, r.block_size): r for r in sweep["sparse_heavy_tail"] }

    # BlockOpt-8BitAdam checks
    d8_256 = dense[("blockopt_8bit", 256)]
    d8_2048 = dense[("blockopt_8bit", 2048)]
    s8_256 = sparse[("blockopt_8bit", 256)]
    assert not d8_256.diverged and d8_256.v_underflow_events == 0
    assert d8_256.hbm_reduction_x >= 3.93 and d8_256.loss_ratio_vs_fp32 <= 1.01
    assert not d8_2048.diverged and d8_2048.v_underflow_events == 0
    assert d8_2048.hbm_reduction_x >= 3.99 and d8_2048.loss_ratio_vs_fp32 <= 1.08
    assert not s8_256.diverged and s8_256.v_underflow_events == 0 and s8_256.loss_ratio_vs_fp32 <= 1.15

    # BlockOpt-4BitAdam checks
    d4_256 = dense[("blockopt_4bit", 256)]
    d4_2048 = dense[("blockopt_4bit", 2048)]
    assert not d4_256.diverged and d4_256.v_underflow_events == 0 and d4_256.hbm_reduction_x >= 7.75
    assert d4_2048.hbm_reduction_x >= 7.96 and d4_2048.loss_ratio_vs_fp32 > 5.0

    # Graveyard checks: Naive linear INT8 & 4-bit diverge via v_t underflow
    d_lin8 = dense[("naive_linear_int8", None)]
    d_lin4 = dense[("naive_linear_4bit", None)]
    assert d_lin8.diverged and d_lin8.v_underflow_events > 8000
    assert d_lin4.diverged and d_lin4.v_underflow_events > 8000

    elapsed = time.perf_counter() - t0
    print("PASS: adamw-8bit-blockwise-quant-state verification succeeded")
    print(f"  Elapsed: {elapsed:.2f}s")
    print(f"  Lean 4: {lean_msg}")
    print(
        f"  Dense Heavy-Tail: BlockOpt-8Bit(B=256)={d8_256.loss_ratio_vs_fp32:.4f}x FP32 "
        f"({d8_256.hbm_reduction_x:.3f}x HBM cut, 0 underflows); "
        f"B=2048={d8_2048.loss_ratio_vs_fp32:.4f}x FP32 ({d8_2048.hbm_reduction_x:.3f}x HBM cut)"
    )
    print(
        f"  Sparse Heavy-Tail: BlockOpt-8Bit(B=256)={s8_256.loss_ratio_vs_fp32:.4f}x FP32 "
        f"({s8_256.hbm_reduction_x:.3f}x HBM cut, 0 underflows)"
    )
    print(
        f"  Graveyard Checks (Dense): Naive Linear INT8={d_lin8.v_underflow_events} v-underflows (DIVERGED); "
        f"Naive Linear 4-Bit={d_lin4.v_underflow_events} v-underflows (DIVERGED); "
        f"Coarse 4-Bit(B=2048)={d4_2048.loss_ratio_vs_fp32:.2f}x FP32 loss"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
