"""Deterministic verification entrypoint for `kv-cache-semantic-lsh-routing/`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from simulator import SemanticKVRoutingFleetSim, generate_semantic_kv_trace


def main() -> int:
    trace = generate_semantic_kv_trace(
        num_requests=2400,
        num_clusters=48,
        shared_blocks=24,
        variant_blocks=4,
        unique_blocks=4,
        variants_per_cluster=4,
        zipf_alpha=1.25,
        arrival_rate_rps=2200.0,
        seed=42,
    )
    sim = SemanticKVRoutingFleetSim(
        num_replicas=128,
        kv_capacity_blocks=192,
        block_prefill_ms=1.4,
        base_overhead_ms=2.0,
        load_cap_eps=0.35,
        po2c_candidates=4,
    )

    m_lsh = sim.run_trace(trace, "Semantic-LSH-ConsistentHash")
    m_po2c = sim.run_trace(trace, "LocalityAware-Po2C-LB")
    m_rr = sim.run_trace(trace, "RoundRobin-PrefixBlind")
    m_greedy = sim.run_trace(trace, "Greedy-ExactHash-NoCap")
    m_exact = sim.run_trace(trace, "ExactHash-BoundedLoad")

    all_metrics = (m_lsh, m_po2c, m_rr, m_greedy, m_exact)
    for m in all_metrics:
        assert m.kv_capacity_invariant_ok, f"{m.policy}: KV capacity invariant violated"
        assert m.num_replicas == 128

    # Novel algorithms beat all falsified baselines
    assert m_lsh.global_prefix_hit_rate > 0.72, f"LSH hit rate too low: {m_lsh.global_prefix_hit_rate}"
    assert m_po2c.global_prefix_hit_rate > 0.78, f"Po2C hit rate too low: {m_po2c.global_prefix_hit_rate}"
    assert m_po2c.p99_ttft_ms < m_greedy.p99_ttft_ms * 0.15, (
        f"Po2C p99 ({m_po2c.p99_ttft_ms:.2f}) must beat Greedy ({m_greedy.p99_ttft_ms:.2f}) by >6x"
    )
    assert m_po2c.global_prefix_hit_rate > m_rr.global_prefix_hit_rate * 2.2, (
        f"Po2C hit rate ({m_po2c.global_prefix_hit_rate:.3f}) must beat RoundRobin ({m_rr.global_prefix_hit_rate:.3f})"
    )
    assert m_lsh.global_prefix_hit_rate > m_exact.global_prefix_hit_rate + 0.02, (
        f"LSH ({m_lsh.global_prefix_hit_rate:.3f}) must beat ExactHash ({m_exact.global_prefix_hit_rate:.3f})"
    )
    assert m_greedy.max_to_mean_load_ratio > 8.0, (
        f"Greedy hotspot skew expected >8x, got {m_greedy.max_to_mean_load_ratio:.2f}x"
    )
    assert m_lsh.max_to_mean_load_ratio < 1.6, (
        f"Bounded-load LSH skew expected <1.6x, got {m_lsh.max_to_mean_load_ratio:.2f}x"
    )

    # Verify Lean 4 proofs
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = Path(__file__).resolve().parent / "proofs.lean"
    if Path(lean_bin).exists() and proofs_path.exists():
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Lean 4 proof check failed:\n{proc.stdout}\n{proc.stderr}"

    print("=== kv-cache-semantic-lsh-routing VERIFY PASS ===")
    for m in all_metrics:
        print(
            f"{m.policy:30s} | hit={m.global_prefix_hit_rate*100:5.1f}% "
            f"| prefill_blks={m.total_prefill_blocks:5d} | mean_TTFT={m.mean_ttft_ms:6.2f}ms "
            f"| p99_TTFT={m.p99_ttft_ms:7.2f}ms | max/mean={m.max_to_mean_load_ratio:4.2f}x"
        )
    prefill_red = m_rr.total_prefill_blocks / m_po2c.total_prefill_blocks
    p99_red = m_greedy.p99_ttft_ms / m_po2c.p99_ttft_ms
    print(f"Prefill compute reduction (Po2C vs RoundRobin): {prefill_red:.2f}x")
    print(f"p99 TTFT reduction (Po2C vs Greedy-ExactHash): {p99_red:.2f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
