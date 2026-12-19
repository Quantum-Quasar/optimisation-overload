"""
Pytest suite for frontier-opt-r6-oss-megatron-sp-redundant-norm.
"""

from __future__ import annotations

import os
import subprocess
import pytest

import sim


@pytest.mark.parametrize("tp", [2, 4, 8, 16])
def test_exact_forward_and_backward_parity(tp):
    """TP+SP matches standard Megatron TP to < 1e-12 on forward and all gradients."""
    r = sim.run_tp_vs_sp_parity(tp=tp, S=64, H=64, H_ff=128, seed=2026)
    assert r.fwd_max_err < 1e-12
    assert r.dx_max_err < 1e-12
    assert r.dw_row_max_err < 1e-12
    assert r.dw_col_max_err < 1e-12
    assert r.dgamma_max_err < 1e-12
    assert r.dbeta_max_err < 1e-12


@pytest.mark.parametrize("tp", [2, 4, 8, 16])
def test_zero_communication_volume_overhead(tp):
    """AllReduce = ReduceScatter + AllGather yields strictly 0 extra bytes."""
    r = sim.run_tp_vs_sp_parity(tp=tp, S=64, H=64, H_ff=128, seed=2026)
    assert r.comm_overhead_bytes == 0
    assert r.sp_comm_bytes == r.tp_comm_bytes


def test_exact_tp_fold_activation_memory_and_norm_flop_reduction():
    """SP-region activation memory shrinks by exact TPx and norm FLOPs drop by (TP-1)/TP."""
    res = sim.run_full_benchmark()
    for r, sc in zip(res["parity"], res["scaling_70b"]):
        assert r.act_mem_reduction_x == float(r.tp)
        assert sc["act_mem_reduction_x"] == float(r.tp)
        assert abs(sc["norm_flops_eliminated_pct"] - ((r.tp - 1) / r.tp) * 100.0) < 1e-6


def test_graveyard_missing_layernorm_wgrad_sync_diverges():
    """Omitting the 2*H LayerNorm d_gamma/d_beta AllReduce causes >90% gradient error at TP>=4."""
    r8 = sim.run_tp_vs_sp_parity(tp=8, S=64, H=64, H_ff=128, seed=2026)
    assert r8.g1_missing_wgrad_sync_rel_err > 0.90


def test_graveyard_internode_tp16_bandwidth_cliff():
    """Extending TP+SP past 8-GPU NVLink onto 50 GB/s IB inflates comm latency >9x."""
    s8 = sim.model_70b_scaling(8)
    s16 = sim.model_70b_scaling(16)
    assert s16["comm_ms_per_layer"] > 9.0 * s8["comm_ms_per_layer"]


def test_deterministic_reproducibility():
    """Repeated runs of run_full_benchmark() produce bit-exact identical results."""
    r1 = sim.run_full_benchmark()
    r2 = sim.run_full_benchmark()
    assert r1 == r2


def test_lean_proofs_compile_cleanly():
    """Lean 4 proofs compile with zero errors using /home/spark/.elan/bin/lean."""
    lab_dir = os.path.dirname(os.path.abspath(__file__))
    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", os.path.join(lab_dir, "proofs.lean")],
        cwd=lab_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean failed: {proc.stdout}\n{proc.stderr}"
