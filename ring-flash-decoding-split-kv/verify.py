"""Deterministic verification entrypoint for `ring-flash-decoding-split-kv/`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from simulator import (
    IB_NDR_H100,
    NVLINK5_B200,
    exact_reference_attention,
    fixed_max_unsafe_lse_merge,
    lse_tree_ring_flash_decode,
    naive_linear_ring_flash_decode,
    simulate_e2e_decode_step_us,
    simulate_ring_reduction_latency_us,
    simulate_warp_load_balancing,
)


def main() -> int:
    rng = np.random.default_rng(42)

    # 1. Exactness parity under adversarial ±50 logit spikes
    H, L, d_h = 8, 2048, 64
    q = rng.standard_normal((H, d_h))
    k = rng.standard_normal((H, L, d_h))
    v = rng.standard_normal((H, L, d_h))
    # Inject extreme logit spikes on rank 5 and rank 13
    k[:, 640, :] = q * 6.0   # ~48 logit spike
    k[:, 1664, :] = q * 7.0  # ~56 logit spike

    ref = exact_reference_attention(q, k, v)
    out_tree, rounds_tree = lse_tree_ring_flash_decode(q, k, v, num_ranks=16)
    out_lin, rounds_lin = naive_linear_ring_flash_decode(q, k, v, num_ranks=16)

    tree_err = float(np.max(np.abs(out_tree - ref)))
    lin_err = float(np.max(np.abs(out_lin - ref)))
    assert tree_err < 1e-13, f"LSE-Tree error too high: {tree_err}"
    assert rounds_tree == 4 and rounds_lin == 15

    # 2. Falsified Baseline 2: FixedMax-Unsafe-LSE-Merge fails with NaN/Inf in FP16
    out_unsafe_fp16 = fixed_max_unsafe_lse_merge(q, k, v, num_ranks=16, use_fp16=True)
    fp16_nan_frac = float(np.mean(~np.isfinite(out_unsafe_fp16)))
    assert fp16_nan_frac == 1.0, f"Expected 100% NaN/Inf in FP16 fixed-max, got {fp16_nan_frac}"

    # 3. Ring reduction latency scaling at P=64 on IB-NDR and NVLink-5
    red_ib_tree = simulate_ring_reduction_latency_us(64, 4, 64, 128, IB_NDR_H100, mode="tree")
    red_ib_lin = simulate_ring_reduction_latency_us(64, 4, 64, 128, IB_NDR_H100, mode="linear")
    ib_red_speedup = red_ib_lin["total_us"] / red_ib_tree["total_us"]

    red_nv_tree = simulate_ring_reduction_latency_us(64, 4, 64, 128, NVLINK5_B200, mode="tree")
    red_nv_lin = simulate_ring_reduction_latency_us(64, 4, 64, 128, NVLINK5_B200, mode="linear")
    nv_red_speedup = red_nv_lin["total_us"] / red_nv_tree["total_us"]
    assert ib_red_speedup > 10.0 and nv_red_speedup > 10.0

    # 4. Straggler-free warp load balancing under ragged KV + clock jitter (P=16)
    kv_per_rank = np.array([16384] * 16, dtype=np.int64)
    rank_speeds = np.array([1.0] * 14 + [0.72, 0.65], dtype=np.float64)
    bal = simulate_warp_load_balancing(kv_per_rank, rank_speeds, num_warps_per_rank=32, micro_tile_tokens=64)
    assert bal["steal_imbalance"] < 1.05, f"WarpSteal imbalance too high: {bal['steal_imbalance']}"
    assert bal["static_imbalance"] > 1.40, f"Static imbalance unexpectedly low: {bal['static_imbalance']}"
    assert bal["makespan_speedup"] > 1.45

    # 5. End-to-end 512K decode step on P=64 IB-NDR (B=4, H_q=64, H_kv=8, d_h=128)
    e2e_novel = simulate_e2e_decode_step_us(524288, 64, 4, 64, 8, 128, IB_NDR_H100, mode="lse_tree_steal", straggler_slowdown=1.45)
    e2e_base = simulate_e2e_decode_step_us(524288, 64, 4, 64, 8, 128, IB_NDR_H100, mode="linear_ring_static", straggler_slowdown=1.45)
    e2e_speedup_ib = e2e_base["total_us"] / e2e_novel["total_us"]

    e2e_nv_novel = simulate_e2e_decode_step_us(524288, 64, 4, 64, 8, 128, NVLINK5_B200, mode="lse_tree_steal", straggler_slowdown=1.45)
    e2e_nv_base = simulate_e2e_decode_step_us(524288, 64, 4, 64, 8, 128, NVLINK5_B200, mode="linear_ring_static", straggler_slowdown=1.45)
    e2e_speedup_nv = e2e_nv_base["total_us"] / e2e_nv_novel["total_us"]
    assert e2e_speedup_ib > 3.0 and e2e_speedup_nv > 2.0

    # 6. Verify Lean 4 proofs if lean binary is available
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = Path(__file__).resolve().parent / "proofs.lean"
    if Path(lean_bin).exists() and proofs_path.exists():
        res = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"Lean 4 proof check failed:\n{res.stdout}\n{res.stderr}"

    print("=== ring-flash-decoding-split-kv VERIFY PASS ===")
    print(f"LSE-Tree FP64 max_err (logit spikes ~56): {tree_err:.3e} (linear: {lin_err:.3e})")
    print(f"FixedMax-Unsafe FP16 non-finite rate: {fp16_nan_frac*100:.1f}%")
    print(f"P=64 IB-NDR reduction: tree={red_ib_tree['total_us']:.2f} us ({int(red_ib_tree['rounds'])} rounds) vs linear={red_ib_lin['total_us']:.2f} us ({int(red_ib_lin['rounds'])} rounds) -> {ib_red_speedup:.2f}x")
    print(f"P=64 NVLink-5 reduction: tree={red_nv_tree['total_us']:.2f} us vs linear={red_nv_lin['total_us']:.2f} us -> {nv_red_speedup:.2f}x")
    print(f"WarpSteal-SplitKV: static_makespan={bal['static_makespan_us']:.2f} us (imbalance={bal['static_imbalance']:.3f}x) -> steal_makespan={bal['steal_makespan_us']:.2f} us (imbalance={bal['steal_imbalance']:.3f}x), speedup={bal['makespan_speedup']:.2f}x")
    print(f"E2E 512K decode (P=64 IB-NDR): {e2e_base['total_us']:.2f} us -> {e2e_novel['total_us']:.2f} us ({e2e_speedup_ib:.2f}x)")
    print(f"E2E 512K decode (P=64 NVLink-5): {e2e_nv_base['total_us']:.2f} us -> {e2e_nv_novel['total_us']:.2f} us ({e2e_speedup_nv:.2f}x)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
