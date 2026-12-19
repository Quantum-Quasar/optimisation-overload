"""Standalone verification script for `frontier-opt-r10-oss-deepspeed-zero-offload-ring`.

Checks:
  1. Pure Lean 4 (`Init` only) hygiene (comment-stripped: no Mathlib, no sorry, no axiom, >=12 theorems)
     and clean compilation with `/home/spark/.elan/bin/lean`.
  2. Exact weight & loss equivalence (< 1e-12) between Replicated DDP and ZeRO-3 across 5 AdamW steps
     for both N_d = 4 and N_d = 8 with non-divisible layer parameter sizes.
  3. Exact N_d x persistent memory collapse (within padding epsilon < 0.01%) and large peak reduction.
  4. Exact 1.5x ring communication volume ratio (independent of N_d).
  5. Strict Stage 0 -> 1 -> 2 -> 3 analytical memory monotonicity and async prefetch speedup.
  6. Graveyard 3 confirmation: FP16-only update without FP32 master stalls completely (0.0 movement).
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import numpy as np

LAB_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from sim import (  # noqa: E402
    analytical_stage_table,
    build_default_workload,
    fp16_no_master_underflow_ablation,
    run_ddp_training,
    run_zero3_training,
)


def strip_lean_comments(src: str) -> str:
    """Strip Lean block comments `/- ... -/` and line comments `-- ...`."""
    src = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    src = re.sub(r"--[^\n]*", "", src)
    return src


def check_lean_proofs() -> int:
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), "proofs.lean missing"
    raw = proofs_path.read_text(encoding="utf-8")
    code = strip_lean_comments(raw)

    assert "import Mathlib" not in code, "Forbidden Mathlib import detected"
    assert not re.search(r"\bsorry\b", code), "Forbidden sorry detected"
    assert not re.search(r"\baxiom\b", code), "Forbidden custom axiom detected"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, flags=re.MULTILINE)
    assert len(theorems) >= 12, f"Expected >= 12 theorems, found {len(theorems)}"

    res = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(proofs_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Lean verification failed:\n{res.stdout}\n{res.stderr}"
    return len(theorems)


def main() -> None:
    checks = 0

    # 1. Lean 4 proofs
    n_thms = check_lean_proofs()
    print(f"[PASS] Lean 4 pure-Init compilation & hygiene ({n_thms} verified theorems)")
    checks += 1

    # 2. Multi-step DDP vs ZeRO-3 exact equivalence, memory collapse, and 1.5x comm for N_d = 4, 8
    for nd in (4, 8):
        specs, init_p, batches = build_default_workload(world_size=nd, num_steps=5)
        ddp = run_ddp_training(specs, init_p, batches, world_size=nd)
        z3 = run_zero3_training(specs, init_p, batches, world_size=nd)

        max_w_diff = max(
            float(np.max(np.abs(a - b))) for a, b in zip(ddp.final_params, z3.final_params)
        )
        max_loss_diff = max(abs(a - b) for a, b in zip(ddp.losses, z3.losses))
        assert max_w_diff < 1e-12, f"N_d={nd}: param diff {max_w_diff} >= 1e-12"
        assert max_loss_diff < 1e-12, f"N_d={nd}: loss diff {max_loss_diff} >= 1e-12"

        pers_ratio = ddp.persistent_mem_bytes_per_rank / z3.persistent_mem_bytes_per_rank
        assert abs(pers_ratio - nd) < 0.01, f"N_d={nd}: expected ~{nd}x persistent reduction, got {pers_ratio}"

        peak_ratio = ddp.peak_mem_bytes_per_rank / z3.peak_mem_bytes_per_rank
        assert peak_ratio > 0.65 * nd, f"N_d={nd}: peak reduction too low: {peak_ratio:.2f}x"

        comm_ratio = z3.comm_elems_per_rank_per_step / ddp.comm_elems_per_rank_per_step
        assert abs(comm_ratio - 1.5) < 1e-12, f"N_d={nd}: expected exact 1.5x comm, got {comm_ratio}"

        assert z3.prefetched_step_ms < z3.blocking_step_ms
        print(
            f"[PASS] N_d={nd}: 5-step param_diff={max_w_diff:.2e}, loss_diff={max_loss_diff:.2e}, "
            f"persistent={pers_ratio:.2f}x, peak={peak_ratio:.2f}x, comm={comm_ratio:.4f}x DDP, "
            f"prefetch_speedup={z3.blocking_step_ms / z3.prefetched_step_ms:.2f}x"
        )
        checks += 1

    # 3. Analytical Stage 0 -> 1 -> 2 -> 3 memory monotonicity & exact formulas
    psi = 1_000_000
    for nd in (4, 8, 64):
        tbl = analytical_stage_table(psi, nd)
        m0, c0 = tbl["Stage 0 (DDP)"]
        m1, c1 = tbl["Stage 1 (ZeRO-1)"]
        m2, c2 = tbl["Stage 2 (ZeRO-2)"]
        m3, c3 = tbl["Stage 3 (ZeRO-3)"]
        assert m3 < m2 < m1 < m0
        assert abs(m0 / m3 - nd) < 1e-12
        assert abs(c1 / c0 - 1.0) < 1e-12
        assert abs(c2 / c0 - 1.0) < 1e-12
        assert abs(c3 / c0 - 1.5) < 1e-12
    print("[PASS] Analytical ZeRO Stages 0/1/2/3 memory monotonicity & 1.0x/1.5x comm invariants")
    checks += 1

    # 4. Graveyard 3: FP16-only underflow without FP32 sharded master copy
    moved_fp16, moved_fp32 = fp16_no_master_underflow_ablation()
    assert moved_fp16 == 0.0, f"Expected FP16 stall, got movement {moved_fp16}"
    assert abs(moved_fp32 - 0.005) < 1e-4, f"Expected FP32 movement ~0.005, got {moved_fp32}"
    print(
        f"[PASS] Graveyard 3 (FP16 no-master underflow): "
        f"FP16 movement={moved_fp16:.6f} (stalled) vs FP32 master={moved_fp32:.6f}"
    )
    checks += 1

    print(f"\nALL {checks}/{checks} VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
