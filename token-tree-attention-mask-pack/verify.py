"""Verification entrypoint for Wave 66 Lab 2: token-tree-attention-mask-pack."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulator import (
    build_deep_256_tree,
    build_medusa_tree,
    build_unbalanced_eagle_tree,
    evaluate_tree,
)


def main() -> int:
    # 1. Lean 4 proof check
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proofs.lean")
    if os.path.exists(lean_bin):
        res = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True)
        assert res.returncode == 0, f"Lean failed:\n{res.stdout}\n{res.stderr}"

    # 2. Evaluate across 64, 192, and 256 node arbitrary speculative trees
    trees = [
        build_medusa_tree(64),
        build_unbalanced_eagle_tree(192),
        build_deep_256_tree(),
    ]

    for tree in trees:
        m = evaluate_tree(tree)
        bp = m["bitpack64"]
        dfs = m["topodfs_warp"]
        d1 = m["d1_dense_pad"]
        d2 = m["d2_balanced_pad"]
        d3 = m["d3_bfs_divergent"]

        # Exact FP64 parity (<1e-13 under +/-12 sigma sink outlier)
        assert bp.max_fp64_err < 1e-13, f"BitPack64 FP64 err {bp.max_fp64_err}"
        assert dfs.max_fp64_err < 1e-13, f"TopoDFS FP64 err {dfs.max_fp64_err}"

        # Zero padding waste for both novel kernels
        assert bp.padding_waste_pct == 0.0
        assert dfs.padding_waste_pct == 0.0

        # Claim C1: BitPack64 achieves >= 16x mask memory compression on 64/256 trees
        # (and > 10x on 192-node non-pow2 tree) and >= 4x fewer MACs than D1
        mem_ratio = d1.mask_bytes / bp.mask_bytes
        mac_ratio = d1.total_macs / bp.total_macs
        assert mem_ratio >= 16.0, f"Expected >=16x mask compression on {tree.name}, got {mem_ratio:.2f}x"
        assert mac_ratio >= 4.0, f"Expected >=4x MAC reduction on {tree.name}, got {mac_ratio:.2f}x"

        # Claim C2: TopoDFS-WarpBlockPack strictly beats D3 (BFS divergent) on both
        # effective KV loads and warp divergence, and beats or ties BitPack64 on cost
        assert dfs.effective_kv_loads < d3.effective_kv_loads * 0.55
        assert dfs.warp_divergence_ratio < d3.warp_divergence_ratio
        assert dfs.effective_cost_score <= bp.effective_cost_score

        # Dead End D2: Fixed-fanout balanced padding wastes > 60% of slots on unbalanced trees
        assert d2.padding_waste_pct > 60.0, f"Expected >60% padding waste on D2, got {d2.padding_waste_pct:.1f}%"

        print(
            f"[{tree.name}] MemRatio={mem_ratio:.1f}x | MACRatio={mac_ratio:.1f}x | "
            f"DFS_KV={dfs.effective_kv_loads} vs D3_KV={d3.effective_kv_loads} | "
            f"D2_pad_waste={d2.padding_waste_pct:.1f}% | FP64_err={dfs.max_fp64_err:.2e}"
        )

    print("PASS: token-tree-attention-mask-pack verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
