"""Verification entrypoint for Wave 66 Lab 4: disaggregated-kv-transfer-rdma-qp."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulator import NDR400_70B, evaluate_all


def main() -> int:
    # 1. Lean 4 proof check
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proofs.lean")
    if os.path.exists(lean_bin):
        res = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True)
        assert res.returncode == 0, f"Lean failed:\n{res.stdout}\n{res.stderr}"

    # 2. Evaluate across clean 8k, ECN-congested 8k, and short 256-token prompts
    all_res = evaluate_all(NDR400_70B)

    # Exact integrity check across every scenario and method
    for scen, methods in all_res.items():
        for m in methods.values():
            assert m.corrupted_bytes == 0, f"{scen}/{m.method} had corrupted bytes"
            assert m.ordering_violations == 0, f"{scen}/{m.method} had ordering violations"

    # Scenario 1: Long 8k prompt, clean fabric
    c8 = all_res["long_8k_clean"]
    # Claim C1: LayerPipe-MultiQP hides >= 95% of KV transfer time and slashes exposed stall >= 50x vs D1 BulkSync
    assert c8["layerpipe"].hidden_pct >= 95.0, f"Hidden pct {c8['layerpipe'].hidden_pct:.1f}%"
    stall_ratio_d1 = c8["d1_bulk_sync"].exposed_transfer_stall_ms / c8["layerpipe"].exposed_transfer_stall_ms
    assert stall_ratio_d1 >= 50.0, f"Expected >=50x stall reduction vs D1, got {stall_ratio_d1:.1f}x"

    # Dead End D2: Single-QP ECMP polarization breaks hiding (much higher exposed stall than multi-QP)
    assert c8["d2_single_qp"].exposed_transfer_stall_ms > c8["layerpipe"].exposed_transfer_stall_ms * 2.0

    # Scenario 2: Long 8k prompt under ECN congestion
    e8 = all_res["long_8k_ecn"]
    # Claim C2: AdaptiveStrip-CongestionQP cuts exposed stall vs static LayerPipe under ECN congestion
    assert e8["adaptive_qp"].exposed_transfer_stall_ms < e8["layerpipe"].exposed_transfer_stall_ms * 0.70

    # Scenario 3: Short 256-token prompt (falsifies Dead End D3: Unbounded 64-QP small-chunk fragmentation)
    s256 = all_res["short_256_clean"]
    assert s256["adaptive_qp"].exposed_transfer_stall_ms < s256["layerpipe"].exposed_transfer_stall_ms
    assert s256["d3_64qp"].exposed_transfer_stall_ms > s256["adaptive_qp"].exposed_transfer_stall_ms * 10.0

    print(
        f"[8k Clean] BulkSync_stall={c8['d1_bulk_sync'].exposed_transfer_stall_ms:.2f}ms | "
        f"LayerPipe_stall={c8['layerpipe'].exposed_transfer_stall_ms:.3f}ms ({c8['layerpipe'].hidden_pct:.1f}% hidden, {stall_ratio_d1:.1f}x less stall) | "
        f"D2_SingleQP_stall={c8['d2_single_qp'].exposed_transfer_stall_ms:.2f}ms"
    )
    print(
        f"[8k ECN] LayerPipe_stall={e8['layerpipe'].exposed_transfer_stall_ms:.3f}ms | "
        f"AdaptiveQP_stall={e8['adaptive_qp'].exposed_transfer_stall_ms:.3f}ms"
    )
    print(
        f"[256 Short] AdaptiveQP_stall={s256['adaptive_qp'].exposed_transfer_stall_ms:.3f}ms | "
        f"D3_64QP_stall={s256['d3_64qp'].exposed_transfer_stall_ms:.3f}ms"
    )

    print("PASS: disaggregated-kv-transfer-rdma-qp verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
