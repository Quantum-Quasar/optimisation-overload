"""Verification entrypoint for Wave 76 Lab 1: prefix-cache-radix-eviction-lfu."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulator import H100_AGENT_CACHE_SPEC, evaluate_all_eviction_policies


def main() -> int:
    # 1. Pure Lean 4.36.0 core proof check
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proofs.lean")
    assert os.path.exists(lean_bin), f"Lean binary not found at {lean_bin}"
    proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"

    # 2. Evaluate eviction policies on deterministic multi-turn agent trace
    res = evaluate_all_eviction_policies(H100_AGENT_CACHE_SPEC, seed=7601)
    hybrid = res["radix_decayed_lfu_lru"]
    pin = res["subtree_cost_radix_pin"]
    d1 = res["d1_pure_lru"]
    d2 = res["d2_pure_lfu"]
    d3 = res["d3_flat_hash_lru"]

    # Exactness invariants across all policies
    for m in res.values():
        assert m.max_used_pages <= m.capacity_pages, f"{m.policy} exceeded HBM capacity"
        assert m.max_kv_fp64_err < 1e-13, f"{m.policy} FP64 KV err {m.max_kv_fp64_err}"
        assert m.dangling_children == 0, f"{m.policy} left dangling children"

    # Tree-valid policies must have zero Swiss-cheese interior holes
    assert hybrid.swiss_cheese_holes == 0
    assert pin.swiss_cheese_holes == 0

    # Claim C1: Radix-Decayed-LFU-LRU strictly beats D1, D2, and D3 on hit rate & prefill latency
    assert hybrid.prefix_hit_rate > d1.prefix_hit_rate + 0.03
    assert hybrid.prefix_hit_rate > d2.prefix_hit_rate + 0.12
    assert hybrid.prefix_hit_rate > d3.prefix_hit_rate + 0.07
    assert hybrid.total_prefill_ms < d1.total_prefill_ms * 0.88
    assert hybrid.total_prefill_ms < d2.total_prefill_ms * 0.68

    # Claim C2: Subtree-Cost-Aware-Radix-Pin strictly dominates Radix-Decayed-LFU-LRU and all baselines
    assert pin.prefix_hit_rate > hybrid.prefix_hit_rate
    assert pin.hot_agent_hit_rate > d1.hot_agent_hit_rate + 0.04
    assert pin.new_active_hit_rate > d2.new_active_hit_rate + 0.25
    assert pin.total_prefill_ms < hybrid.total_prefill_ms
    assert pin.total_prefill_ms < d1.total_prefill_ms * 0.84
    assert pin.total_prefill_ms < d2.total_prefill_ms * 0.65

    # Dead-end D3 falsification: flat-hash LRU creates >100 Swiss-cheese prefix holes
    assert d3.swiss_cheese_holes >= 100

    print(
        f"[H100-RadixKV Cap={H100_AGENT_CACHE_SPEC.capacity_pages}pg] "
        f"Hybrid={hybrid.prefix_hit_rate*100:.2f}% ({hybrid.total_prefill_ms:.1f}ms) | "
        f"SubtreePin={pin.prefix_hit_rate*100:.2f}% ({pin.total_prefill_ms:.1f}ms) | "
        f"D1_LRU={d1.prefix_hit_rate*100:.2f}% ({d1.total_prefill_ms:.1f}ms) | "
        f"D2_LFU={d2.prefix_hit_rate*100:.2f}% ({d2.total_prefill_ms:.1f}ms) | "
        f"D3_Flat={d3.prefix_hit_rate*100:.2f}% (holes={d3.swiss_cheese_holes})"
    )
    print("PASS: prefix-cache-radix-eviction-lfu verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
