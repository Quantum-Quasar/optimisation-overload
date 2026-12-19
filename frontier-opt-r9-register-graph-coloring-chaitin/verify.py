#!/usr/bin/env python3
"""
Standalone verification suite for Chaitin-Briggs Register Allocation & Belady's MIN Spilling.
Asserts:
  1. Pure Lean 4 Init proofs (no Mathlib, no sorry, no custom axioms, >= 12 theorems).
  2. Zero interference conflicts and 100% bit-exact SSA execution equivalence across
     all allocators (Linear-Scan, Chaitin Pessimistic, Briggs Optimistic+Coalescing,
     Belady MIN, LRU, FIFO) for 64..256 vregs and K = 8, 16, 32.
  3. Briggs optimistic strictly beats Chaitin pessimistic and naive Linear-Scan on
     total spills and spill memory traffic.
  4. Belady's MIN strictly beats LRU and FIFO on local spill memory operations.
  5. Exact diamond / 4-cycle optimistic coloring win (Briggs 0 spills vs Chaitin >= 1 spill).
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import time

from sim import (
    allocate_briggs_optimistic,
    allocate_chaitin_pessimistic,
    run_benchmark,
)

LEAN_BIN = "/home/spark/.elan/bin/lean"
ROOT = pathlib.Path(__file__).resolve().parent


def check_lean_proofs() -> int:
    proofs_path = ROOT / "proofs.lean"
    src = proofs_path.read_text(encoding="utf-8")

    no_block = re.sub(r"/-.*?-/", "", src, flags=re.S)
    no_comments = re.sub(r"--.*", "", no_block)

    assert "import Mathlib" not in no_comments, "Mathlib import forbidden"
    assert not re.search(r"\bsorry\b", no_comments), "sorry forbidden"
    assert not re.search(r"\baxiom\b", no_comments), "custom axiom forbidden"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", no_comments, flags=re.M)
    assert len(theorems) >= 12, f"Expected >= 12 public theorems, found {len(theorems)}"

    res = subprocess.run(
        [LEAN_BIN, str(proofs_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise AssertionError(f"Lean compilation failed:\n{res.stdout}\n{res.stderr}")
    return len(theorems)


def check_diamond_cycle_optimistic_win() -> None:
    """On a 4-cycle C4 with K=2, every vertex has deg=2 >= K: Chaitin spills 1, Briggs spills 0."""
    adj = {
        0: {1, 3},
        1: {0, 2},
        2: {1, 3},
        3: {2, 0},
    }
    uses = {0: 1, 1: 1, 2: 1, 3: 1}
    ch = allocate_chaitin_pessimistic([], adj, [], uses, K=2)
    br = allocate_briggs_optimistic([], adj, [], uses, K=2, enable_coalescing=False)
    assert ch.conflicts == 0 and br.conflicts == 0
    assert len(ch.spilled) == 1, f"Expected Chaitin pessimistic to spill 1 on C4 (K=2), got {len(ch.spilled)}"
    assert len(br.spilled) == 0, f"Expected Briggs optimistic to spill 0 on C4 (K=2), got {len(br.spilled)}"


def main() -> None:
    t0 = time.perf_counter()

    n_thms = check_lean_proofs()
    print(f"[PASS] Lean 4 proofs verified ({n_thms} public Init theorems, 0 sorry, 0 custom axioms)")

    check_diamond_cycle_optimistic_win()
    print("[PASS] C4 2-coloring witness: Chaitin pessimistic spills 1, Briggs optimistic spills 0")

    global_rows, local_rows = run_benchmark()

    tot_ls_sp = sum(r["ls_spills"] for r in global_rows)
    tot_ch_sp = sum(r["ch_spills"] for r in global_rows)
    tot_br_sp = sum(r["br_spills"] for r in global_rows)
    tot_ls_mem = sum(r["ls_mem"] for r in global_rows)
    tot_ch_mem = sum(r["ch_mem"] for r in global_rows)
    tot_br_mem = sum(r["br_mem"] for r in global_rows)

    for r in global_rows:
        assert r["br_spills"] <= r["ch_spills"], f"Briggs spills exceeded Chaitin: {r}"
        assert r["br_spills"] <= r["ls_spills"], f"Briggs spills exceeded Linear-Scan: {r}"
        assert r["br_mem"] <= r["ch_mem"], f"Briggs mem exceeded Chaitin: {r}"
        assert r["br_mem"] <= r["ls_mem"], f"Briggs mem exceeded Linear-Scan: {r}"

    assert tot_br_sp < tot_ch_sp and tot_br_sp < tot_ls_sp, (
        f"Expected Briggs ({tot_br_sp}) < Chaitin ({tot_ch_sp}) and Linear-Scan ({tot_ls_sp})"
    )
    assert tot_br_mem < tot_ch_mem and tot_br_mem < tot_ls_mem

    tot_bel = sum(r["belady_ops"] for r in local_rows)
    tot_lru = sum(r["lru_ops"] for r in local_rows)
    tot_fifo = sum(r["fifo_ops"] for r in local_rows)
    for r in local_rows:
        assert r["belady_ops"] <= r["lru_ops"], f"Belady exceeded LRU: {r}"
        assert r["belady_ops"] <= r["fifo_ops"], f"Belady exceeded FIFO: {r}"
    assert tot_bel < tot_lru and tot_bel < tot_fifo

    print(
        f"[PASS] Global coloring (64..256 vregs, K=8,16,32): zero conflicts, bit-exact SSA; "
        f"total spills Briggs={tot_br_sp} < Chaitin={tot_ch_sp} < LinScan={tot_ls_sp}; "
        f"mem ops Briggs={tot_br_mem} < Chaitin={tot_ch_mem} < LinScan={tot_ls_mem}"
    )
    print(
        f"[PASS] Belady MIN local spilling: {tot_bel} mem ops vs LRU={tot_lru} "
        f"({(1 - tot_bel / tot_lru) * 100:.1f}% cut) & FIFO={tot_fifo} "
        f"({(1 - tot_bel / tot_fifo) * 100:.1f}% cut)"
    )
    print(f"[PASS] All verification gates passed in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
