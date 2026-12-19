"""
Full verification suite for frontier-opt-r2-oss-sglang-radix-prefix-tree.
Verifies:
  1. Pure Lean 4 proofs (proofs.lean: >=8 Init-only theorems, 0 sorry, 0 Mathlib, 0 axioms).
  2. RadixCache structural invariants (edge-split exactness, lock_ref eviction safety,
     evictable + protected conservation, cascading LRU parent leaf eviction).
  3. 3x-10x prefill FLOP reduction of Radix-LPF across multi-turn, few-shot, and ToT workloads,
     and strict dominance of Radix-LPF over both NoCache-FCFS and Radix-FCFS.
Exits 0 on PASS.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

from sim import RadixCache, run_all_benchmarks

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


def strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def verify_lean_proofs() -> int:
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    cleaned = strip_lean_comments(proofs_path.read_text(encoding="utf-8"))
    assert not re.search(r"\bsorry\b", cleaned), "Found forbidden 'sorry' in proofs.lean"
    assert not re.search(r"\bimport\s+Mathlib\b", cleaned), "Found forbidden 'import Mathlib'"
    assert not re.search(r"^\s*axiom\s+", cleaned, flags=re.MULTILINE), "Found forbidden 'axiom'"
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", cleaned, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >=8 theorems, found {len(theorems)}"

    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean compilation failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def verify_radix_invariants() -> None:
    cache = RadixCache(capacity_tokens=32)
    # 1. Insert [1..10], then match/split on [1..5, 99, 100]
    hit1, n1 = cache.insert(tuple(range(1, 11)))
    assert hit1 == 0 and cache.total_size == 10 and cache.evictable_size == 10
    kv, split_node = cache.match_prefix((1, 2, 3, 4, 5, 99, 100))
    assert len(kv) == 5 and cache.total_splits == 1
    assert split_node.key == (1, 2, 3, 4, 5)

    # 2. Lock split_node and verify eviction NEVER evicts locked tokens
    cache.inc_lock_ref(split_node)
    assert cache.protected_size == 5 and cache.evictable_size == 5
    evicted = cache.evict(100)
    assert evicted == 5, f"Only unlocked child (5 tok) should be evicted, got {evicted}"
    assert cache.protected_size == 5 and cache.evictable_size == 0

    # 3. Unlock and verify cascading eviction frees remaining 5 tokens
    cache.dec_lock_ref(split_node)
    assert cache.protected_size == 0 and cache.evictable_size == 5
    evicted2 = cache.evict(100)
    assert evicted2 == 5 and cache.total_size == 0


def verify_benchmarks() -> dict:
    results = run_all_benchmarks()
    by_key = {(r.workload_name, r.policy): r for r in results}

    for wl in ("multi_turn_agent", "few_shot_batch", "tree_of_thought"):
        nc = by_key[(wl, "NoCache-FCFS")]
        fcfs = by_key[(wl, "Radix-FCFS")]
        lpf = by_key[(wl, "Radix-LPF")]

        assert lpf.prefill_flop_reduction >= 5.0, (
            f"Expected >=5x FLOP reduction for {wl} Radix-LPF, got {lpf.prefill_flop_reduction:.2f}x"
        )
        assert lpf.prefix_hit_rate >= 0.80, (
            f"Expected >=80% prefix hit rate for {wl} Radix-LPF, got {lpf.prefix_hit_rate*100:.1f}%"
        )
        assert lpf.actual_prefill_gflops < fcfs.actual_prefill_gflops, (
            f"Radix-LPF must strictly beat Radix-FCFS on {wl}"
        )
        assert lpf.actual_prefill_gflops < nc.actual_prefill_gflops

    assert by_key[("few_shot_batch", "Radix-LPF")].edge_splits >= 4
    assert by_key[("tree_of_thought", "Radix-LPF")].edge_splits >= 12
    return by_key


def main() -> int:
    t0 = time.perf_counter()
    n_thms = verify_lean_proofs()
    verify_radix_invariants()
    by_key = verify_benchmarks()
    dt = time.perf_counter() - t0

    mt = by_key[("multi_turn_agent", "Radix-LPF")]
    fs = by_key[("few_shot_batch", "Radix-LPF")]
    tot = by_key[("tree_of_thought", "Radix-LPF")]
    tot_fcfs = by_key[("tree_of_thought", "Radix-FCFS")]

    print(f"[PASS] Lean 4 proofs verified: {n_thms} pure Init theorems (0 sorry, 0 Mathlib, 0 axioms)")
    print(f"[PASS] RadixCache structural invariants (split, lock_ref safety, cascading LRU) verified")
    print(
        f"[PASS] Radix-LPF prefill FLOP reduction: "
        f"multi_turn={mt.prefill_flop_reduction:.2f}x ({mt.prefix_hit_rate*100:.1f}% hit) | "
        f"few_shot={fs.prefill_flop_reduction:.2f}x ({fs.prefix_hit_rate*100:.1f}% hit) | "
        f"ToT={tot.prefill_flop_reduction:.2f}x ({tot.prefix_hit_rate*100:.1f}% hit, vs Radix-FCFS {tot_fcfs.prefill_flop_reduction:.2f}x)"
    )
    print(f"[PASS] All frontier-opt-r2-oss-sglang-radix-prefix-tree checks passed in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
