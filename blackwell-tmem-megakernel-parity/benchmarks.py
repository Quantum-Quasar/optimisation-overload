"""Deterministic benchmark suite sweeping sequence lengths 4K..256K, batch sizes 1..128,
Hopper vs Blackwell architectures, and adversarial falsification regimes.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from hardware_model import (  # noqa: E402
    B200_SPEC,
    H100_SPEC,
    DecodeWorkload,
    allocate_megakernel_resources,
    simulate_decode_step,
)


def run_benchmark_matrix() -> Dict[str, object]:
    """Run full sweep across L in {4K..256K}, B in {1..128}, Hopper vs Blackwell, and dead ends."""
    seq_lens = [4096, 16384, 65536, 131072, 262144]
    batch_sizes = [1, 4, 16, 32, 64, 128]

    # 1. Core comparison at canonical decode regimes (B=32, L=4K..256K)
    core_rows: List[Dict[str, object]] = []
    for L in seq_lens:
        w = DecodeWorkload(batch_size=32, seq_len=L)
        b200_unfused = simulate_decode_step(B200_SPEC, w, "unfused_multi_kernel")
        b200_mega = simulate_decode_step(B200_SPEC, w, "tmem_fuse_mega")
        b200_3stage = simulate_decode_step(B200_SPEC, w, "tmem_overfused_3stage")
        h100_unfused = simulate_decode_step(H100_SPEC, w, "unfused_multi_kernel")
        h100_mega = simulate_decode_step(H100_SPEC, w, "hopper_persistent_mega")
        h100_uniform = simulate_decode_step(H100_SPEC, w, "uniform_no_setmaxnreg")

        core_rows.append(
            {
                "seq_len": L,
                "batch_size": 32,
                "b200_unfused_us": b200_unfused.total_us,
                "b200_tmem_mega_us": b200_mega.total_us,
                "b200_speedup_vs_unfused": b200_unfused.total_us / b200_mega.total_us,
                "b200_3stage_us": b200_3stage.total_us,
                "b200_3stage_slowdown_vs_2stage": b200_3stage.total_us / b200_mega.total_us,
                "h100_unfused_us": h100_unfused.total_us,
                "h100_mega_us": h100_mega.total_us,
                "h100_mega_slowdown_vs_unfused": h100_mega.total_us / h100_unfused.total_us,
                "h100_uniform_us": h100_uniform.total_us,
                "h100_uniform_slowdown_vs_unfused": h100_uniform.total_us / h100_unfused.total_us,
                "b200_mega_vs_h100_mega_speedup": h100_mega.total_us / b200_mega.total_us,
            }
        )

    # 2. Batch-size sweep at L=65536 (exposes tiny-grid underutilization B=1..8 and AdaSplit-KV recovery)
    batch_rows: List[Dict[str, object]] = []
    for B in batch_sizes:
        w = DecodeWorkload(batch_size=B, seq_len=65536)
        b200_unfused = simulate_decode_step(B200_SPEC, w, "unfused_multi_kernel")
        b200_mega = simulate_decode_step(B200_SPEC, w, "tmem_fuse_mega")
        b200_static = simulate_decode_step(B200_SPEC, w, "tmem_fuse_mega_static_grid")
        batch_rows.append(
            {
                "batch_size": B,
                "seq_len": 65536,
                "base_ctas": B * w.num_kv_heads,
                "b200_unfused_us": b200_unfused.total_us,
                "b200_tmem_mega_us": b200_mega.total_us,
                "b200_tmem_mega_split_kv": b200_mega.split_kv,
                "b200_tmem_mega_sm_util": b200_mega.sm_utilization,
                "b200_static_us": b200_static.total_us,
                "b200_static_sm_util": b200_static.sm_utilization,
                "b200_static_slowdown_vs_unfused": b200_static.total_us / b200_unfused.total_us,
                "adasplit_recovery_speedup": b200_static.total_us / b200_mega.total_us,
                "b200_mega_speedup_vs_unfused": b200_unfused.total_us / b200_mega.total_us,
            }
        )

    # 3. High-state grammar regime (KIVI-3b + multi-token grammar, cons_base_rf=184):
    #    Tests uniform_no_setmaxnreg (168 cap -> 16-reg spill) vs asymmetric setmaxnreg (40, 200) on B200
    w_high = DecodeWorkload(batch_size=32, seq_len=65536, high_state_grammar=True)
    b200_high_mega = simulate_decode_step(B200_SPEC, w_high, "tmem_fuse_mega")
    b200_high_uniform = simulate_decode_step(B200_SPEC, w_high, "uniform_no_setmaxnreg")
    high_state_ablation = {
        "b200_high_mega_us": b200_high_mega.total_us,
        "b200_high_uniform_us": b200_high_uniform.total_us,
        "b200_high_uniform_spill_regs": b200_high_uniform.allocation.rf_spill_regs_per_cons_thread,
        "b200_high_mega_spill_regs": b200_high_mega.allocation.rf_spill_regs_per_cons_thread,
        "b200_high_uniform_slowdown": b200_high_uniform.total_us / b200_high_mega.total_us,
        "b200_high_uniform_wasted_prod_regs": b200_high_uniform.allocation.wasted_prod_regs,
    }

    # 4. Allocation summary table
    allocs = {
        "h100_uniform": allocate_megakernel_resources(H100_SPEC, "uniform_no_setmaxnreg"),
        "h100_asym_mega": allocate_megakernel_resources(H100_SPEC, "hopper_persistent_mega"),
        "b200_tmem_mega": allocate_megakernel_resources(B200_SPEC, "tmem_fuse_mega"),
        "b200_overfused_3stage": allocate_megakernel_resources(B200_SPEC, "tmem_overfused_3stage"),
        "b200_high_state_uniform": allocate_megakernel_resources(
            B200_SPEC, "uniform_no_setmaxnreg", high_state_grammar=True
        ),
        "b200_high_state_mega": allocate_megakernel_resources(
            B200_SPEC, "tmem_fuse_mega", high_state_grammar=True
        ),
    }

    return {
        "core_rows": core_rows,
        "batch_rows": batch_rows,
        "high_state_ablation": high_state_ablation,
        "allocs": allocs,
    }


def format_report(results: Dict[str, object]) -> str:
    lines: List[str] = []
    lines.append("=== Sequence-Length Sweep (B=32, H_q=32, H_kv=8, D=128, V=128K) ===")
    lines.append(
        f"{'L':>8} | {'B200 Unf':>9} | {'B200 Mega':>9} | {'Gain':>6} | "
        f"{'B200 3Stg':>9} | {'3Stg/2Stg':>9} | {'H100 Unf':>9} | {'H100 Mega':>9} | {'H100 C1x':>8} | {'H100 Uni':>9}"
    )
    for r in results["core_rows"]:  # type: ignore
        lines.append(
            f"{r['seq_len']:>8} | {r['b200_unfused_us']:>8.2f}u | {r['b200_tmem_mega_us']:>8.2f}u | "
            f"{r['b200_speedup_vs_unfused']:>5.2f}x | {r['b200_3stage_us']:>8.2f}u | "
            f"{r['b200_3stage_slowdown_vs_2stage']:>8.2f}x | {r['h100_unfused_us']:>8.2f}u | "
            f"{r['h100_mega_us']:>8.2f}u | {r['h100_mega_slowdown_vs_unfused']:>7.2f}x | "
            f"{r['h100_uniform_us']:>8.2f}u"
        )

    lines.append("\n=== Batch-Size Sweep at L=65536 (B200, 148 SMs) ===")
    lines.append(
        f"{'B':>4} | {'CTAs':>5} | {'Unf us':>8} | {'Static us':>9} | {'Stat Util':>9} | "
        f"{'Mega us':>8} | {'SplitKV':>7} | {'Mega Util':>9} | {'Gain':>6} | {'Recov':>6}"
    )
    for r in results["batch_rows"]:  # type: ignore
        lines.append(
            f"{r['batch_size']:>4} | {r['base_ctas']:>5} | {r['b200_unfused_us']:>7.2f}u | "
            f"{r['b200_static_us']:>8.2f}u | {r['b200_static_sm_util']*100:>8.2f}% | "
            f"{r['b200_tmem_mega_us']:>7.2f}u | {r['b200_tmem_mega_split_kv']:>7} | "
            f"{r['b200_tmem_mega_sm_util']*100:>8.2f}% | {r['b200_mega_speedup_vs_unfused']:>5.2f}x | "
            f"{r['adasplit_recovery_speedup']:>5.2f}x"
        )

    hs = results["high_state_ablation"]  # type: ignore
    lines.append(
        f"\n=== High-State Grammar Ablation (B=32, L=65536, B200, R_base=184) ===\n"
        f"  Asymmetric setmaxnreg (40,200): {hs['b200_high_mega_us']:.2f} us (spill={hs['b200_high_mega_spill_regs']} regs)\n"
        f"  Uniform no-setmaxnreg (168,168): {hs['b200_high_uniform_us']:.2f} us "
        f"(spill={hs['b200_high_uniform_spill_regs']} regs, wasted_prod={hs['b200_high_uniform_wasted_prod_regs']}, "
        f"slowdown={hs['b200_high_uniform_slowdown']:.2f}x)"
    )
    return "\n".join(lines)


if __name__ == "__main__":
    res = run_benchmark_matrix()
    print(format_report(res))
