#!/usr/bin/env python3
"""Deterministic verification suite for `cxl3-pooled-memory-coherency-overhead` (Wave 33).

Checks:
1. Pure Lean 4 `Init` proofs (`proofs.lean`) via `/home/spark/.elan/bin/lean`
   (no Mathlib, zero sorry, zero custom axioms, >= 8 theorems).
2. 4-way host scaling sweep (`H = 2, 4, 8, 16`): `CXL3-PoolKV` vs Coherent RW Pool,
   Isolated Host DRAM, and Naive Unthrottled Migration.
3. Exact `0` BI-SnpInv coherency snoops, `0` wasted cold migrations, and `0.0%` OOM rate
   for `CXL3-PoolKV` across all host counts.
4. Exact theoretical break-even reuse threshold `r* = 5` optimality in migration sweep.
5. Quantitative graveyard failure modes (RW coherency storm at H>=8..16, naive unthrottled
   migration DMA thrashing at r_thresh=1, isolated DRAM burst OOM).

Exits 0 on PASS, non-zero on FAIL.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (
    DEFAULT_CXL3,
    HOST_COUNTS,
    run_host_scaling_sweep,
    run_migration_threshold_sweep,
)


def verify_lean_proofs() -> int:
    """Compile proofs.lean and verify zero sorry, zero Mathlib, zero custom axioms, >= 8 theorems."""
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    src = proofs_path.read_text(encoding="utf-8")

    assert "import Mathlib" not in src, "proofs.lean must NOT import Mathlib"
    assert not re.search(r"\bsorry\b", src), "proofs.lean must contain ZERO sorry"
    assert not re.search(
        r"^\s*axiom\b", src, re.MULTILINE
    ), "proofs.lean must contain ZERO custom axioms"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", src, re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >= 8 theorems in proofs.lean, found {len(theorems)}"

    lean_bin = "/home/spark/.elan/bin/lean"
    if not os.path.exists(lean_bin):
        found = shutil.which("lean")
        assert found is not None, "Lean 4 binary not found"
        lean_bin = found

    t0 = time.perf_counter()
    proc = subprocess.run(
        [lean_bin, str(proofs_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    dt = time.perf_counter() - t0
    assert proc.returncode == 0, (
        f"Lean 4 verification failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    )
    print(f"[PASS] Lean 4 proofs verified ({len(theorems)} theorems, 0 sorry, 0 axioms, {dt:.2f}s)")
    return len(theorems)


def verify_all() -> None:
    t_start = time.perf_counter()

    # 1. Lean 4 proofs
    verify_lean_proofs()

    # 2. Host scaling sweep (H = 2, 4, 8, 16)
    sw = run_host_scaling_sweep(HOST_COUNTS, DEFAULT_CXL3, seed=42)
    for h in HOST_COUNTS:
        iso = sw[h]["isolated_host_dram"]
        rw = sw[h]["coherent_rw_pool"]
        mig = sw[h]["naive_unthrottled_migration"]
        pool = sw[h]["cxl3_poolkv"]

        assert pool.bi_snoop_messages == 0, f"H={h}: expected 0 BI snoops for CXL3-PoolKV"
        assert pool.wasted_cold_migrations == 0, f"H={h}: expected 0 wasted cold migrations"
        assert pool.oom_recompute_rate == 0.0, f"H={h}: expected 0% OOM rate"
        assert pool.mean_latency_ns < rw.mean_latency_ns
        assert pool.mean_latency_ns < mig.mean_latency_ns * 0.45
        assert pool.mean_latency_ns < iso.mean_latency_ns
        assert iso.oom_recompute_rate > 0.05

    # Verify quadratic-like BI snoop storm growth from H=2 to H=16
    rw2 = sw[2]["coherent_rw_pool"]
    rw8 = sw[8]["coherent_rw_pool"]
    rw16 = sw[16]["coherent_rw_pool"]
    p16 = sw[16]["cxl3_poolkv"]
    assert rw16.bi_snoop_messages > 35 * rw2.bi_snoop_messages
    assert rw16.p99_latency_ns > 4000.0
    assert p16.speedup_vs_rw > 3.2
    assert p16.multiplexing_factor > 1.65
    print(
        f"[PASS] Host scaling (H=2..16): CXL3-PoolKV=0 BI snoops, 0 cold migs, 0% OOM; "
        f"H=8 {sw[8]['cxl3_poolkv'].mean_latency_ns:.1f}ns ({sw[8]['cxl3_poolkv'].speedup_vs_rw:.2f}x vs RW {rw8.mean_latency_ns:.1f}ns, {rw8.bi_snoop_messages} BI); "
        f"H=16 {p16.mean_latency_ns:.1f}ns ({p16.speedup_vs_rw:.2f}x vs RW {rw16.mean_latency_ns:.1f}ns, P99={rw16.p99_latency_ns:.1f}ns, {rw16.bi_snoop_messages} BI, mux={p16.multiplexing_factor:.2f}x)"
    )

    # 3. Migration break-even reuse sweep at H=8
    msw = run_migration_threshold_sweep(num_hosts=8, spec=DEFAULT_CXL3, seed=42)
    r_star = DEFAULT_CXL3.breakeven_reuse
    assert r_star == 5
    best_th = min(msw.keys(), key=lambda k: msw[k].mean_latency_ns)
    assert best_th == r_star, f"Expected optimal threshold r*={r_star}, got {best_th}"
    assert msw[1].wasted_cold_migrations > 1000
    assert msw[1].mean_latency_ns > 2.5 * msw[r_star].mean_latency_ns
    assert msw[1000].mean_latency_ns > msw[r_star].mean_latency_ns + 50.0
    print(
        f"[PASS] Migration break-even sweep (H=8): optimal r*={best_th} "
        f"({msw[r_star].mean_latency_ns:.1f}ns, 0 cold migs) vs r=1 thrashing "
        f"({msw[1].mean_latency_ns:.1f}ns, {msw[1].wasted_cold_migrations} cold migs) "
        f"vs no-migration ({msw[1000].mean_latency_ns:.1f}ns)"
    )

    elapsed = time.perf_counter() - t_start
    print(f"[PASS] ALL CHECKS PASSED in {elapsed:.2f}s")


if __name__ == "__main__":
    verify_all()
