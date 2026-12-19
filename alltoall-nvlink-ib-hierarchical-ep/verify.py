#!/usr/bin/env python3
"""Full deterministic verification suite for `alltoall-nvlink-ib-hierarchical-ep`.

Verifies:
1. Pure Lean 4 `Init` proofs (`proofs.lean`): compiles cleanly with exit 0,
   >= 8 theorems, zero `import Mathlib`, zero `sorry`, zero custom axioms.
2. EP=64..1024 sweep in `sim.py`:
   - Formal bounds: max_unique_nodes <= min(k, M, N_nodes)
   - IB traffic reduction >= 2.0x under node-limited M=4, k=8
   - HierEP strictly beats both Flat All-to-All and Naive Two-Hop across all EP scales
3. All 4 graveyard failure modes reproduced quantitatively.
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
import time

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import run_ep_sweep, probe_graveyard_failures, WorkloadConfig  # noqa: E402


def find_lean_binary() -> str:
    lean_path = Path("/home/spark/.elan/bin/lean")
    if lean_path.exists():
        return str(lean_path)
    return "lean"


def check_lean_proofs() -> dict:
    proof_file = LAB_DIR / "proofs.lean"
    text = proof_file.read_text(encoding="utf-8")

    # Strip comments before scanning for sorry / axiom / theorem / Mathlib
    code_lines = []
    in_block = False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("/-"):
            in_block = True
        if in_block:
            if "-/" in s:
                in_block = False
            continue
        if s.startswith("--"):
            continue
        code_lines.append(line)
    code_only = "\n".join(code_lines)

    assert not re.search(r"^\s*import\s+Mathlib", code_only, flags=re.MULTILINE), "Mathlib import forbidden"
    assert not re.search(r"\bsorry\b", code_only), "sorry forbidden"
    assert not re.search(r"^\s*axiom\b", code_only, flags=re.MULTILINE), "custom axiom forbidden"

    theorems = re.findall(r"^\s*theorem\s+(\w+)", code_only, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >= 8 theorems, found {len(theorems)}"

    t0 = time.perf_counter()
    proc = subprocess.run(
        [find_lean_binary(), str(proof_file)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    elapsed = time.perf_counter() - t0
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return {"theorem_count": len(theorems), "elapsed_s": elapsed, "theorems": theorems}


def main() -> int:
    t0 = time.perf_counter()
    print("=== alltoall-nvlink-ib-hierarchical-ep Verification ===")

    lean_res = check_lean_proofs()
    print(
        f"[PASS] Lean 4 Init proofs: {lean_res['theorem_count']} theorems, "
        f"0 Mathlib, 0 sorry, 0 axioms ({lean_res['elapsed_s']:.2f}s)"
    )

    workload = WorkloadConfig()
    rows = run_ep_sweep(workload=workload)
    print("\n--- EP=64..1024 Sweep (8 GPUs/node, NVLink 900 GB/s, IB 50 GB/s, k=8, M=4, C=4) ---")
    print(f"{'EP':>5} {'Nodes':>5} {'Flat-IB(MB)':>11} {'Hier-IB(MB)':>11} {'IB-Red':>7} {'Flat(us)':>10} {'Naive2H(us)':>11} {'HierEP(us)':>10} {'vsFlat':>7} {'vsNaive':>8}")
    for r in rows:
        assert r["max_unique_nodes_limited"] <= min(workload.top_k, workload.node_limit_m, r["num_nodes"])
        assert r["ib_traffic_reduction"] >= 2.0, f"Expected >=2.0x IB reduction at EP={r['ep_size']}"
        assert r["hierep_total_us"] < r["flat_total_us"], f"HierEP did not beat Flat at EP={r['ep_size']}"
        assert r["flat_total_us"] < r["naive_twohop_total_us"], f"Naive2H should be slower than Flat at EP={r['ep_size']}"
        print(
            f"{r['ep_size']:5d} {r['num_nodes']:5d} {r['flat_ib_mb']:11.1f} {r['hierep_ib_mb']:11.1f} "
            f"{r['ib_traffic_reduction']:6.2f}x {r['flat_total_us']:10.1f} {r['naive_twohop_total_us']:11.1f} "
            f"{r['hierep_total_us']:10.1f} {r['speedup_vs_flat']:6.2f}x {r['speedup_vs_naive']:7.2f}x"
        )

    gv = probe_graveyard_failures()
    assert gv["G1_small_batch_inversion"]["flat_faster_at_T1"] is True
    assert gv["G1_small_batch_inversion"]["crossover_tokens_per_gpu"] == 2
    assert gv["G2_unconstrained_dedup_collapse"]["unconstrained_dedup_factor"] < 1.05
    assert gv["G2_unconstrained_dedup_collapse"]["limited_M4_dedup_factor"] >= 2.0
    assert abs(gv["G3_single_leader_bottleneck"]["serialization_factor"] - 8.0) < 1e-9
    assert gv["G4_naive_twohop_regression"]["naive_overhead_vs_flat_pct"] > 10.0

    print(
        f"\n[PASS] G1 small-batch inversion: Flat ({gv['G1_small_batch_inversion']['decode_T1_flat_us']:.2f}us) "
        f"< HierEP ({gv['G1_small_batch_inversion']['decode_T1_hierep_us']:.2f}us) at T=1; crossover at T={gv['G1_small_batch_inversion']['crossover_tokens_per_gpu']}\n"
        f"[PASS] G2 unconstrained dedup collapse (EP=1024): dedup={gv['G2_unconstrained_dedup_collapse']['unconstrained_dedup_factor']:.3f}x "
        f"(vs {gv['G2_unconstrained_dedup_collapse']['limited_M4_dedup_factor']:.2f}x with M=4)\n"
        f"[PASS] G3 single-leader bottleneck: {gv['G3_single_leader_bottleneck']['serialization_factor']:.1f}x IB serialization "
        f"({gv['G3_single_leader_bottleneck']['leader_slowdown_vs_flat']:.2f}x slower than Flat)\n"
        f"[PASS] G4 naive two-hop regression: +{gv['G4_naive_twohop_regression']['naive_overhead_vs_flat_pct']:.2f}% slower than Flat"
    )

    elapsed = time.perf_counter() - t0
    print(f"\nALL CHECKS PASSED in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
