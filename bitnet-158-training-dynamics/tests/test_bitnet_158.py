"""Unit and numerical-parity tests for `bitnet-158-training-dynamics`."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_LAB_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _LAB_DIR not in sys.path:
    sys.path.insert(0, _LAB_DIR)

from benchmarks import (  # noqa: E402
    run_core_training_dynamics_benchmark,
    run_exact_ternary_parity_checks,
    run_lr_amplification_sweep,
    run_width_capacity_and_isomem_sweep,
)
from quantization import (  # noqa: E402
    absmean_quantize_ternary,
    hysteresis_absmean_quantize_ternary,
    pack_ternary_5_per_byte,
    simulate_bf16,
    ternary_matmul_add_only,
    ternary_matmul_int8_add_only,
    unpack_ternary_5_per_byte,
)
from scaling_energy import compute_exact_energy_accounting, run_scaling_crossover_sweep  # noqa: E402
from training import TrainConfig, make_synthetic_dataset, train_model  # noqa: E402


def test_exact_ternary_add_only_and_packing_parity() -> None:
    par = run_exact_ternary_parity_checks()
    assert par["fp64_max_err"] < 1e-12
    assert par["int32_mismatches"] == 0.0
    assert par["pack_mismatches"] == 0.0
    assert par["compression_ratio"] == pytest.approx(10.0, abs=1e-12)


def test_pack_unpack_non_multiple_of_five() -> None:
    rng = np.random.default_rng(7)
    q = rng.integers(-1, 2, size=(7, 11), dtype=np.int8)
    packed, shape = pack_ternary_5_per_byte(q)
    assert packed.dtype == np.uint8
    assert np.all(packed <= 242)
    unpacked = unpack_ternary_5_per_byte(packed, shape)
    assert np.array_equal(q, unpacked)


def test_hysteresis_prevents_small_boundary_chatter() -> None:
    # Weights normalized by gamma: w = [1.0, 0.45, -1.0, -0.45] -> gamma = 0.725
    # With prev_q = [+1, +1, -1, -1] and margin = 0.15:
    # w_norm[1] = 0.45 / 0.725 = 0.6207 >= 0.35 -> stays +1
    # Now push w slightly below 0.5*gamma (0.45*gamma): standard flips to 0, hysteresis keeps +1
    w = np.array([1.0, 0.44, -1.0, -0.44, 0.0], dtype=np.float64)
    prev_q = np.array([1, 1, -1, -1, 0], dtype=np.int8)
    # Standard AbsMean
    q_std, gamma = absmean_quantize_ternary(w)
    # Construct exact boundary perturbation at 0.44 * gamma
    w_pert = np.array([1.5 * gamma, 0.44 * gamma, -1.5 * gamma, -0.44 * gamma, 0.0])
    q_std_p, _ = absmean_quantize_ternary(w_pert)
    q_hyst_p, _ = hysteresis_absmean_quantize_ternary(w_pert, prev_q, margin=0.15)
    # Under margin=0.15, entries at +/-0.44*gamma remain pinned to +/-1
    assert q_hyst_p[1] == 1 and q_hyst_p[3] == -1
    assert q_std.dtype == np.int8 and q_std_p.dtype == np.int8


def test_bf16_rounding_preserves_range_and_precision() -> None:
    x = np.array([0.0, 1.0, -2.5, 3.14159265], dtype=np.float64)
    y = simulate_bf16(x)
    assert y[0] == 0.0 and y[1] == 1.0 and y[2] == -2.5
    assert abs(y[3] - x[3]) < 0.02


def test_core_training_dynamics_hystbit_dominance_and_damping() -> None:
    core = run_core_training_dynamics_benchmark()
    hb = core["hystbit_158"]
    bf = core["bf16_adamw"]
    low = core["bitnet_low_lr"]
    nohyst = core["bitnet_boosted_no_hyst"]
    nonorm = core["bitnet_no_absmean_no_norm"]

    assert hb.final_val_loss < bf.final_val_loss
    assert hb.final_val_loss < low.final_val_loss
    assert hb.final_val_loss < nohyst.final_val_loss
    assert nonorm.final_val_loss > 1.0 and nonorm.zero_sparsity > 0.95
    assert nohyst.late_flip_rate > 20.0 * hb.late_flip_rate


def test_lr_amplification_breaks_trapping() -> None:
    lr_map = dict(run_lr_amplification_sweep())
    assert lr_map[3.5].final_val_loss < 0.65 * lr_map[1.0].final_val_loss
    assert lr_map[3.5].dead_zone_trapped_frac < lr_map[1.0].dead_zone_trapped_frac


def test_tiny_model_capacity_cliff_and_isomem_win() -> None:
    widths = run_width_capacity_and_isomem_sweep()
    assert widths[16]["hystbit_158"].final_val_loss > widths[16]["bf16_adamw"].final_val_loss + 0.10
    assert widths[128]["hystbit_158"].weight_mem_kb < widths[32]["bf16_adamw"].weight_mem_kb
    assert widths[128]["hystbit_158"].final_val_loss < 0.60 * widths[32]["bf16_adamw"].final_val_loss


def test_energy_accounting_and_scaling_crossover() -> None:
    e = compute_exact_energy_accounting(zero_sparsity=0.35)
    assert e.compute_mac_energy_reduction > 8.0
    assert e.weight_memory_compression == pytest.approx(10.0)
    sc = run_scaling_crossover_sweep(tokens_b=100.0)
    iso_p = {sp.params_b: sp for sp in sc["iso_param"]}
    assert not iso_p[0.70].bitnet_beats_iso_param
    assert iso_p[3.00].bitnet_beats_iso_param
    assert all(row["bitnet_wins"] for row in sc["iso_memory"])


def test_training_determinism() -> None:
    ds = make_synthetic_dataset(d_in=16, d_out=8, n_train=256, n_val=64, seed=99)
    cfg = TrainConfig(method="hystbit_158", d_in=16, d_hidden=32, d_out=8, num_steps=40, lr=3e-3, hysteresis_max=0.14, seed=7)
    r1 = train_model(cfg, dataset=ds)
    r2 = train_model(cfg, dataset=ds)
    assert r1 == r2
