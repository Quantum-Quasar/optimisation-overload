"""Standalone verification script for `frontier-opt-r6-oss-deepep-dedup-alltoall`.

Checks:
  1. Pure Lean 4 (`Init` only) hygiene (comment-stripped: no Mathlib, no sorry, no axiom, >=10 theorems)
     and clean compilation with `/home/spark/.elan/bin/lean`.
  2. Exact token-to-expert delivery parity and FP64 combine parity (< 1e-12).
  3. Analytical bounds (dedup IB sends <= min(k, N_nodes), strict savings on shared nodes).
  4. Quantitative 8-node x 8-GPU IB traffic reduction (2x-3.4x on M=4..2) and latency speedups.
  5. Graveyard failure modes (all-node broadcast inflation, dispatch-only dedup degradation,
     PCIe-only low-NVLink/IB-ratio regression).
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

LAB_DIR = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from sim import (  # noqa: E402
    ClusterConfig,
    CommMetrics,
    evaluate_communication,
    generate_routing_workload,
    run_full_benchmark,
    verify_exact_parity,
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
    assert len(theorems) >= 10, f"Expected >= 10 theorems, found {len(theorems)}"

    res = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(proofs_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Lean verification failed:\n{res.stdout}\n{res.stderr}"
    return len(theorems)


def main() -> None:
    checks_passed = 0

    # 1. Lean 4 verification
    num_theorems = check_lean_proofs()
    print(f"[PASS] Lean 4 pure-Init compilation & hygiene ({num_theorems} verified theorems)")
    checks_passed += 1

    # 2. Exact parity across multiple regimes
    cfg = ClusterConfig()
    for reg in ("uniform", "node_limited_M4", "node_limited_M2", "zipf_clustered"):
        max_diff, exact_deliv = verify_exact_parity(cfg, num_tokens=128, sim_dim=32, regime=reg, seed=7)
        assert exact_deliv, f"Delivery parity failed for {reg}"
        assert max_diff < 1e-12, f"Combine parity failed for {reg}: {max_diff}"
    print("[PASS] Exact token-to-expert delivery & FP64 combine parity (< 1e-12) across all regimes")
    checks_passed += 1

    # 3. Full 8-node x 8-GPU benchmark invariants
    bench = run_full_benchmark(num_tokens_per_gpu=256, seed=42)
    results: dict[str, CommMetrics] = {r.regime: r for r in bench["results"]}  # type: ignore[union-attr]

    for reg, r in results.items():
        assert r.dedup_ib_dispatch_msgs <= r.flat_ib_dispatch_msgs, f"{reg}: dedup > flat"
        assert r.avg_dedup_remote_sends_per_tok <= min(cfg.top_k, cfg.num_nodes), (
            f"{reg}: violated min(k, N_nodes) upper bound"
        )
        assert r.latency_speedup_x > 1.0, f"{reg}: expected speedup > 1.0x, got {r.latency_speedup_x}"
    print("[PASS] Analytical min(k, N_nodes) bound and universal Hopper latency speedup (> 1.0x)")
    checks_passed += 1

    # 4. Quantitative IB traffic reduction targets (2x-4x regime at k=8)
    m4 = results["node_limited_M4"]
    m3 = results["node_limited_M3"]
    m2 = results["node_limited_M2"]
    assert m4.ib_total_reduction_x >= 2.0, f"M=4 IB reduction too low: {m4.ib_total_reduction_x:.2f}x"
    assert m3.ib_total_reduction_x >= 2.4, f"M=3 IB reduction too low: {m3.ib_total_reduction_x:.2f}x"
    assert m2.ib_total_reduction_x >= 3.3, f"M=2 IB reduction too low: {m2.ib_total_reduction_x:.2f}x"
    assert m4.latency_speedup_x >= 1.6, f"M=4 speedup too low: {m4.latency_speedup_x:.2f}x"
    assert m2.latency_speedup_x >= 2.3, f"M=2 speedup too low: {m2.latency_speedup_x:.2f}x"
    print(
        f"[PASS] IB reduction & speedup verified: "
        f"M=4 ({m4.ib_total_reduction_x:.2f}x IB, {m4.latency_speedup_x:.2f}x lat), "
        f"M=3 ({m3.ib_total_reduction_x:.2f}x IB, {m3.latency_speedup_x:.2f}x lat), "
        f"M=2 ({m2.ib_total_reduction_x:.2f}x IB, {m2.latency_speedup_x:.2f}x lat)"
    )
    checks_passed += 1

    # 5. Graveyard 2: All-node broadcast inflates IB traffic
    assert m4.broadcast_vs_dedup_inflation_x > 2.0
    assert m2.broadcast_vs_dedup_inflation_x > 3.9
    print(
        f"[PASS] Graveyard 2 (All-Node Broadcast) inflation verified: "
        f"{m4.broadcast_vs_dedup_inflation_x:.2f}x (M=4), {m2.broadcast_vs_dedup_inflation_x:.2f}x (M=2)"
    )
    checks_passed += 1

    # 6. Graveyard 3: Dispatch-only dedup loses >50% of IB reduction on M=2
    assert m2.dispatch_only_dedup_total_reduction_x < 1.6
    assert m2.ib_total_reduction_x > 2.0 * m2.dispatch_only_dedup_total_reduction_x
    print(
        f"[PASS] Graveyard 3 (Dispatch-Only Dedup) degradation verified: "
        f"M=2 drops from {m2.ib_total_reduction_x:.2f}x to {m2.dispatch_only_dedup_total_reduction_x:.2f}x"
    )
    checks_passed += 1

    # 7. Graveyard 4: PCIe-only node regression (violates Theorem 10 NVLink/IB ratio)
    pcie: CommMetrics = bench["pcie_ablation"]  # type: ignore[assignment]
    assert pcie.latency_speedup_x < 0.6, f"Expected PCIe regression < 0.6x, got {pcie.latency_speedup_x}"
    print(
        f"[PASS] Graveyard 4 (PCIe-Only Low Intra-Node BW) regression verified: "
        f"{pcie.latency_speedup_x:.2f}x ({pcie.flat_latency_us:.1f} us -> {pcie.dedup_latency_us:.1f} us)"
    )
    checks_passed += 1

    # 8. Edge case: single-node routing (M=1) achieves max dedup factor up to k
    wl_m1 = generate_routing_workload(cfg, 1024, "node_limited_M1", seed=99)
    r_m1 = evaluate_communication(cfg, wl_m1)
    assert r_m1.avg_dedup_remote_sends_per_tok <= 1.0
    assert r_m1.ib_total_reduction_x >= 5.0
    print(
        f"[PASS] Edge-case M=1 single-node routing: "
        f"dedup IB/tok={r_m1.avg_dedup_remote_sends_per_tok:.3f} (<=1.0), "
        f"IB reduction={r_m1.ib_total_reduction_x:.2f}x"
    )
    checks_passed += 1

    print(f"\nALL {checks_passed}/{checks_passed} VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
