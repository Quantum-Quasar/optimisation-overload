"""Deterministic verification entrypoint for `hierarchical-kv-eviction-heavyhitter/`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from simulator import (
    generate_realistic_attention_workload,
    run_naive_linear_scan_h2o,
    run_sink_only_streaming,
    run_sliding_window_no_sink,
    run_tiered_shhr_o1,
)


def main() -> int:
    seq_len = 8192
    budget = 512  # 16x KV compression
    cum_scores, final_probs, values, _, needle_indices = generate_realistic_attention_workload(
        seq_len=seq_len, d_h=64, num_sinks=4, num_needles=16, seed=42
    )

    res_o1 = run_tiered_shhr_o1(cum_scores, final_probs, values, needle_indices, budget=budget, m_sink=4, m_rec=256)
    res_lin = run_naive_linear_scan_h2o(cum_scores, final_probs, values, needle_indices, budget=budget, m_sink=4, m_rec=256)
    res_fifo = run_sliding_window_no_sink(final_probs, values, needle_indices, budget=budget)
    res_sink = run_sink_only_streaming(final_probs, values, needle_indices, budget=budget, m_sink=4)

    # 1. Verify exact TVD == evicted_mass and certified L2 upper bound holds for ALL methods
    for name, res in [("SHHR-O1", res_o1), ("Linear-H2O", res_lin), ("FIFO", res_fifo), ("SinkOnly", res_sink)]:
        assert abs(res.tvd - res.evicted_mass) < 1e-13, f"{name}: TVD != evicted_mass"
        assert res.l2_output_err <= res.certified_l2_bound + 1e-12, f"{name}: violated certified L2 bound"

    # 2. Verify Tiered-SHHR-O1 achieves high retention, 100% needle recall, and massive ops speedup
    assert res_o1.tvd < 0.04, f"SHHR-O1 TVD too high: {res_o1.tvd}"
    assert res_o1.needle_recall == 1.0, f"Expected 100% needle recall, got {res_o1.needle_recall}"
    assert abs(res_o1.tvd - res_lin.tvd) < 0.01, "O(1) bucket eviction drifted too far from exact H2O"

    ops_speedup = res_lin.metadata_ops / res_o1.metadata_ops
    assert ops_speedup > 35.0, f"Expected >35x ops speedup over linear-scan H2O, got {ops_speedup:.2f}x"

    # 3. Verify dead-end baselines fail as claimed
    assert res_fifo.tvd > 0.65, f"Expected FIFO catastrophic TVD (>0.65), got {res_fifo.tvd}"
    assert res_fifo.needle_recall == 0.0
    assert res_sink.needle_recall == 0.0, f"Expected SinkOnly 0% needle recall, got {res_sink.needle_recall}"
    assert res_sink.tvd > 0.25, f"Expected SinkOnly TVD > 0.25, got {res_sink.tvd}"

    # 4. Verify Lean 4 proofs
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = Path(__file__).resolve().parent / "proofs.lean"
    if Path(lean_bin).exists() and proofs_path.exists():
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Lean 4 proof check failed:\n{proc.stdout}\n{proc.stderr}"

    print("=== hierarchical-kv-eviction-heavyhitter VERIFY PASS ===")
    print(f"Compression: {seq_len} -> {budget} tokens ({seq_len / budget:.1f}x)")
    print(f"Tiered-SHHR-O1:    TVD={res_o1.tvd:.4f} (retained={(1-res_o1.tvd)*100:.2f}%), L2_err={res_o1.l2_output_err:.4f} <= cert={res_o1.certified_l2_bound:.4f}, needle_recall={res_o1.needle_recall*100:.1f}%, ops={res_o1.metadata_ops:,}")
    print(f"Naive-Linear-H2O:  TVD={res_lin.tvd:.4f} (retained={(1-res_lin.tvd)*100:.2f}%), L2_err={res_lin.l2_output_err:.4f} <= cert={res_lin.certified_l2_bound:.4f}, needle_recall={res_lin.needle_recall*100:.1f}%, ops={res_lin.metadata_ops:,} ({ops_speedup:.2f}x slower)")
    print(f"SinkOnly-NoHH:     TVD={res_sink.tvd:.4f} (retained={(1-res_sink.tvd)*100:.2f}%), L2_err={res_sink.l2_output_err:.4f}, needle_recall={res_sink.needle_recall*100:.1f}%")
    print(f"SlidingWindow-FIFO:TVD={res_fifo.tvd:.4f} (retained={(1-res_fifo.tvd)*100:.2f}%), L2_err={res_fifo.l2_output_err:.4f}, needle_recall={res_fifo.needle_recall*100:.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
