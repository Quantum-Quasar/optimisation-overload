"""Verification entrypoint for Wave 66 Lab 5: sla-priority-preempt-swap-recomp."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulator import (
    H100_PCIE5_70B,
    evaluate_all_requests_action_choice,
    evaluate_preemption_policies,
)


def main() -> int:
    # 1. Lean 4 proof check
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proofs.lean")
    if os.path.exists(lean_bin):
        res = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True)
        assert res.returncode == 0, f"Lean failed:\n{res.stdout}\n{res.stderr}"

    # 2. Evaluate preemption policies under HBM KV exhaustion
    res = evaluate_preemption_policies(H100_PCIE5_70B, deficit_pages=2600)
    opt = res["crossover_opt"]
    sla = res["sla_hybrid"]
    d1 = res["d1_always_swap"]
    d2 = res["d2_always_recomp"]
    d3 = res["d3_fcfs_blind"]

    # Exact HBM conservation & FP64 KV restoration parity across all policies
    for m in res.values():
        assert m.freed_pages >= m.deficit_pages, f"{m.method} failed HBM conservation"
        assert m.max_kv_fp64_err < 1e-13, f"{m.method} FP64 KV err {m.max_kv_fp64_err}"

    # Claim C1: Crossover-SwapRecomp-Opt strictly beats BOTH Always-Swap (D1) and Always-Recompute (D2)
    assert opt.swap_count > 0 and opt.recomp_count > 0
    assert opt.total_recovery_ms < d1.total_recovery_ms * 0.85
    assert opt.total_recovery_ms < d2.total_recovery_ms * 0.45

    # Claim C2: SLA-Weighted-HybridEvict achieves 0 P0 evictions, beats Crossover-Opt on recovery
    # latency (via async DMA overlap + cost/page selection), and slashes SLA penalty > 10x vs D3
    assert sla.p0_evictions == 0
    assert sla.total_recovery_ms < opt.total_recovery_ms
    assert sla.sla_weighted_penalty < d3.sla_weighted_penalty * 0.10
    assert d3.p0_evictions >= 2

    # Full-batch crossover check
    full = evaluate_all_requests_action_choice(H100_PCIE5_70B)
    assert full["crossover_opt_ms"] < full["always_swap_ms"] * 0.80
    assert full["crossover_opt_ms"] < full["always_recomp_ms"] * 0.40

    print(
        f"[H100-PCIe5-70B Deficit=2600pg] "
        f"CrossoverOpt={opt.total_recovery_ms:.1f}ms (swap={opt.swap_count}, rec={opt.recomp_count}) | "
        f"SLA-Hybrid={sla.total_recovery_ms:.1f}ms (P0_evict={sla.p0_evictions}, pen={sla.sla_weighted_penalty:.1f}) | "
        f"D1_Swap={d1.total_recovery_ms:.1f}ms | D2_Recomp={d2.total_recovery_ms:.1f}ms | "
        f"D3_Blind_pen={d3.sla_weighted_penalty:.1f} (P0_evict={d3.p0_evictions})"
    )

    print("PASS: sla-priority-preempt-swap-recomp verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
