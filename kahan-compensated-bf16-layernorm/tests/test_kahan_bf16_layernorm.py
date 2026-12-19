"""Unit and numerical-parity tests for `kahan-compensated-bf16-layernorm`."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    bf16_add,
    evaluate_method,
    generate_wide_hidden_state,
    hierarchical_neumaier_sum_bf16,
    naive_bf16_sum,
    run_all_benchmarks,
    run_kahan_vs_neumaier_cancellation_stress,
    to_bf16,
)


def test_bf16_stagnation_threshold_at_256() -> None:
    s = to_bf16(np.array([256.0], dtype=np.float32))
    one = to_bf16(np.array([1.0], dtype=np.float32))
    assert float(bf16_add(s, one)[0]) == 256.0


def test_hierarchical_neumaier_eliminates_128k_stagnation() -> None:
    ones = to_bf16(np.ones(131072, dtype=np.float32))
    naive = naive_bf16_sum(ones, n_lanes=32)
    neum = hierarchical_neumaier_sum_bf16(ones, n_lanes=512)
    assert naive < 20000.0
    assert abs(neum - 131072.0) / 131072.0 < 1e-2


def test_one_pass_bf16_catastrophic_cancellation() -> None:
    x = generate_wide_hidden_state(seed=17, hidden_dim=65536, mean_shift=32.0, outlier_spike=0.0)
    d2 = evaluate_method("Naive-OnePass-BF16-E2MinusEsq", x)
    a2 = evaluate_method("Hierarchical-BlockNeumaier-Welford-BF16", x)
    assert d2.var_rel_err > 0.80
    assert a2.var_rel_err < 1e-2


def test_neumaier_beats_classic_kahan_on_signed_cancellation_spike() -> None:
    ex, neu, kah = run_kahan_vs_neumaier_cancellation_stress()
    assert ex == 2.0
    assert neu == 2.0
    assert kah == 0.0


def test_rmsnorm_and_layernorm_nonnegative_variance() -> None:
    x = generate_wide_hidden_state(seed=41, hidden_dim=131072, mean_shift=24.0, outlier_spike=128.0)
    a1 = evaluate_method("Neumaier-BF16-WarpReduce-RMSNorm", x)
    a2 = evaluate_method("Hierarchical-BlockNeumaier-Welford-BF16", x)
    assert not a1.negative_var_detected
    assert not a2.negative_var_detected
    assert a2.rms_rel_err < 5e-3


def test_benchmarks_deterministic() -> None:
    r1 = run_all_benchmarks()
    r2 = run_all_benchmarks()
    assert len(r1) == 3
    for a, b in zip(r1, r2):
        assert a["alg2"].var_rel_err == b["alg2"].var_rel_err
        assert a["alg2"].rms_rel_err == b["alg2"].rms_rel_err
