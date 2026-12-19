#!/usr/bin/env python3
"""Deterministic verification suite for systolic-array-weight-stationary-util."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from sim import (  # noqa: E402
    TOTAL_MACS_PER_CYCLE,
    run_batch_sweep,
    run_moe_grouped_gemm_benchmark,
    simulate_policy,
)


def find_lean() -> str | None:
    cand = Path("/home/spark/.elan/bin/lean")
    if cand.exists():
        return str(cand)
    return shutil.which("lean")


def main() -> int:
    t0 = time.perf_counter()
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        status = "PASS" if cond else "FAIL"
        print(f"[{status}] {msg}")
        if not cond:
            failures.append(msg)

    # 1. Exact silicon MAC conservation across all array architectures
    for pol in ("fixed_256_ws", "fixed_128_os", "fixed_256_os", "over_partitioned_16_ws", "sysflow_array_util"):
        r = simulate_policy(pol, m=16)
        assert r.num_subarrays * r.array_dim * r.array_dim == TOTAL_MACS_PER_CYCLE
    check(True, f"Exact silicon MAC conservation ({TOTAL_MACS_PER_CYCLE} MACs/cycle across all 5 policies)")

    # 2. Tall-skinny decode sweep B in [1..256]
    sweep = run_batch_sweep()

    # Check B=16: SysFlow (OS-Fold4x) vs Fixed 256 WS & Fixed 128 OS
    r16_sf = sweep[16]["sysflow_array_util"]
    r16_w256 = sweep[16]["fixed_256_ws"]
    r16_o128 = sweep[16]["fixed_128_os"]
    sp16_w = r16_w256.total_cycles / r16_sf.total_cycles
    sp16_o = r16_o128.total_cycles / r16_sf.total_cycles
    check(
        r16_sf.dataflow_used == "OS-Fold4x"
        and r16_sf.utilization_pct > 85.0
        and r16_w256.utilization_pct < 7.0
        and sp16_w > 14.0
        and sp16_o > 7.0,
        (
            f"Tall-skinny decode B=16: SysFlow[{r16_sf.dataflow_used}]={r16_sf.total_cycles} cyc ({r16_sf.utilization_pct:.1f}%) "
            f"-> {sp16_w:.2f}x vs Fix256-WS ({r16_w256.utilization_pct:.1f}%), {sp16_o:.2f}x vs Fix128-OS ({r16_o128.utilization_pct:.1f}%)"
        ),
    )

    # Check B=64: dynamic switch from OS-Fold to WS
    r64_sf = sweep[64]["sysflow_array_util"]
    r64_w256 = sweep[64]["fixed_256_ws"]
    r64_o128 = sweep[64]["fixed_128_os"]
    check(
        r64_sf.dataflow_used == "WS"
        and r64_sf.utilization_pct > 99.0
        and r64_w256.total_cycles / r64_sf.total_cycles > 3.95
        and r64_o128.total_cycles / r64_sf.total_cycles > 2.0,
        (
            f"Dynamic WS/OS switch at B=64: SysFlow[{r64_sf.dataflow_used}]={r64_sf.total_cycles} cyc ({r64_sf.utilization_pct:.1f}%) "
            f"-> {r64_w256.total_cycles / r64_sf.total_cycles:.2f}x vs Fix256-WS, {r64_o128.total_cycles / r64_sf.total_cycles:.2f}x vs Fix128-OS"
        ),
    )

    # Check B=144: OS quantization cliff vs SysFlow WS
    r144_sf = sweep[144]["sysflow_array_util"]
    r144_o128 = sweep[144]["fixed_128_os"]
    r144_w256 = sweep[144]["fixed_256_ws"]
    check(
        r144_sf.utilization_pct > 99.0
        and r144_o128.utilization_pct < 56.0
        and r144_o128.total_cycles / r144_sf.total_cycles > 1.80,
        (
            f"OS quantization cliff B=144: SysFlow={r144_sf.utilization_pct:.1f}% vs Fix128-OS={r144_o128.utilization_pct:.1f}% "
            f"({r144_o128.total_cycles / r144_sf.total_cycles:.2f}x faster) & Fix256-WS={r144_w256.utilization_pct:.1f}%"
        ),
    )

    # Check universal dominance across all B in [1..256]
    all_dom = all(
        row["sysflow_array_util"].total_cycles <= min(
            row["fixed_256_ws"].total_cycles,
            row["fixed_128_os"].total_cycles,
            row["fixed_256_os"].total_cycles,
            row["over_partitioned_16_ws"].total_cycles,
        )
        for row in sweep.values()
    )
    check(all_dom, "SysFlow-ArrayUtil dominates all 4 baseline/graveyard policies across every B in [1..256]")

    # 3. Imbalanced 8-Expert MoE Grouped GEMM benchmark
    moe = run_moe_grouped_gemm_benchmark()
    sf_cyc, sf_util = moe["sysflow_array_util"]
    w256_cyc, w256_util = moe["fixed_256_ws"]
    o128_cyc, o128_util = moe["fixed_128_os"]
    op16_cyc, op16_util = moe["over_partitioned_16_ws"]
    check(
        sf_util > 65.0
        and w256_cyc / sf_cyc > 9.0
        and o128_cyc / sf_cyc > 4.5
        and op16_cyc / sf_cyc > 1.9,
        (
            f"MoE 8-Expert Grouped GEMM: SysFlow={sf_cyc} cyc ({sf_util:.1f}%) -> "
            f"{w256_cyc / sf_cyc:.2f}x vs Fix256-WS ({w256_util:.1f}%), "
            f"{o128_cyc / sf_cyc:.2f}x vs Fix128-OS ({o128_util:.1f}%), "
            f"{op16_cyc / sf_cyc:.2f}x vs OverPart16 ({op16_util:.1f}%)"
        ),
    )

    # 4. Lean 4 pure Init proofs (>= 8 theorems, 0 sorry, 0 Mathlib, 0 custom axioms)
    lean_bin = find_lean()
    proofs_path = HERE / "proofs.lean"
    check(lean_bin is not None and proofs_path.exists(), f"Lean 4 binary & proofs.lean present ({lean_bin})")
    if lean_bin and proofs_path.exists():
        raw = proofs_path.read_text()
        txt = re.sub(r"/-.*?-/", "", raw, flags=re.S)
        txt = re.sub(r"--.*", "", txt)
        has_sorry = bool(re.search(r"\bsorry\b", txt))
        has_mathlib = bool(re.search(r"\bimport\s+Mathlib\b", txt))
        has_axiom = bool(re.search(r"\baxiom\b", txt))
        thm_count = len(re.findall(r"\btheorem\s+", txt))
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, timeout=60)
        check(
            proc.returncode == 0 and not has_sorry and not has_mathlib and not has_axiom and thm_count >= 8,
            f"Lean 4 proofs ({thm_count} theorems): rc={proc.returncode}, sorry={has_sorry}, mathlib={has_mathlib}, axiom={has_axiom}",
        )

    elapsed = time.perf_counter() - t0
    check(elapsed < 20.0, f"Runtime budget <20s satisfied ({elapsed:.2f}s)")
    print(f"\nElapsed: {elapsed:.2f}s | Failures: {len(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
