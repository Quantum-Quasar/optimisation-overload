"""Pytest suite (>=6 thorough tests) for `frontier-opt-r1-sageattention-smooth-qk-opt`."""

from pathlib import Path
import sys
import numpy as np

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (
    exact_attention_fp64,
    exact_smoothed_attention_fp64,
    generate_outlier_qkv,
    run_accuracy_benchmark,
    run_flop_savings_sweep,
    tiled_deferred_rescale_attention_fp64,
)


def _row(rows: list[dict], method: str) -> dict:
    for r in rows:
        if r["method"] == method:
            return r
    raise KeyError(method)


def test_exact_fp64_smooth_kv_shift_invariance():
    for seed in (7, 42, 99):
        Q, K, V = generate_outlier_qkv(seq_len=256, head_dim=128, seed=seed)
        ref = exact_attention_fp64(Q, K, V)
        smooth = exact_smoothed_attention_fp64(Q, K, V)
        max_err = float(np.max(np.abs(ref - smooth)))
        assert max_err < 1e-13, f"Smooth-KV exactness failed: {max_err}"


def test_exact_fp64_deferred_rescale_equivalence():
    Q, K, V = generate_outlier_qkv(seq_len=256, head_dim=128, seed=42)
    ref = exact_attention_fp64(Q, K, V)
    tiled = tiled_deferred_rescale_attention_fp64(Q, K, V, block_c=32)
    max_err = float(np.max(np.abs(ref - tiled)))
    assert max_err < 1e-13, f"Deferred-rescale exactness failed: {max_err}"


def test_key_smoothing_slashes_energy_and_dynamic_range():
    acc = run_accuracy_benchmark(seq_len=512, head_dim=128, seed=42)
    assert acc["k_energy_smooth"] < acc["k_energy_raw"]
    assert acc["k_energy_reduction_x"] > 20.0
    assert acc["k_range_reduction_x"] > 5.0


def test_sageattention2pp_cuts_rmse_over_5x_vs_naive_int8():
    acc = run_accuracy_benchmark(seq_len=512, head_dim=128, seed=42)
    rows = acc["rows"]
    naive = _row(rows, "Naive-PerWarp-INT8-Raw")
    sage1 = _row(rows, "SageAttention-SmoothK")
    sage2 = _row(rows, "SageAttention2++-SmoothKV")
    assert sage2["rmse"] < sage1["rmse"] < naive["rmse"]
    assert sage2["rmse_reduction_vs_naive"] >= 5.0
    assert sage2["cosine_sim"] >= 0.99999


def test_graveyard_naive_int4_and_pertensor_degrade_badly():
    acc = run_accuracy_benchmark(seq_len=512, head_dim=128, seed=42)
    rows = acc["rows"]
    int4 = _row(rows, "Naive-INT4-Raw")
    pt = _row(rows, "PerTensor-INT8-Raw")
    sage2 = _row(rows, "SageAttention2++-SmoothKV")
    assert int4["rmse"] > 50.0 * sage2["rmse"]
    assert int4["cosine_sim"] < 0.99
    assert pt["rmse"] > 6.0 * sage2["rmse"]


def test_flop_and_division_elimination_scales_to_nearly_50_pct():
    sweep = run_flop_savings_sweep(head_dim=128, block_r=64, block_c=64)
    assert len(sweep) == 4
    for row in sweep:
        assert row["eliminated_ops_pct"] > 47.0
        assert row["eliminated_divs_per_row"] == row["num_k_tiles"] - 1
    assert sweep[-1]["seq_len"] == 32768
    assert sweep[-1]["eliminated_ops_pct"] > 49.5


def test_deterministic_reproducibility():
    a1 = run_accuracy_benchmark(seq_len=512, head_dim=128, seed=42)
    a2 = run_accuracy_benchmark(seq_len=512, head_dim=128, seed=42)
    assert a1 == a2


def test_bias_variance_exact_numerical_identity():
    _, K, _ = generate_outlier_qkv(seq_len=256, head_dim=64, seed=13)
    mu = np.mean(K, axis=0, keepdims=True)
    lhs = float(np.sum((K - mu) ** 2) + K.shape[0] * np.sum(mu ** 2))
    rhs = float(np.sum(K ** 2))
    assert abs(lhs - rhs) < 1e-9
