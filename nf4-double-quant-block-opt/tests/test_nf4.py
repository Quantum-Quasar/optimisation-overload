"""Unit and numerical-parity tests for `nf4-double-quant-block-opt`."""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    NF4_CODEBOOK,
    double_quant_scales_log,
    double_quant_scales_linear,
    generate_llm_weight_workload,
    run_alg1_nf4_logscale_dq,
    run_alg2_nf4_adaptive_pareto_dq,
    run_all_benchmarks,
    run_d1_int4_uniform_single,
    run_d2_nf4_coarse_b512,
    run_d3_nf4_naive_4bit_linear_dq,
)


def test_nf4_codebook_properties() -> None:
    assert NF4_CODEBOOK.size == 16
    assert np.all(np.diff(NF4_CODEBOOK) > 0.0)
    assert NF4_CODEBOOK[0] == -1.0 and NF4_CODEBOOK[-1] == 1.0
    assert np.sum(NF4_CODEBOOK < 0.0) == 7
    assert np.sum(NF4_CODEBOOK == 0.0) == 1
    assert np.sum(NF4_CODEBOOK > 0.0) == 8


def test_log_scale_dq_preserves_dynamic_range() -> None:
    rng = np.random.default_rng(42)
    scales = np.exp(rng.uniform(np.log(1e-3), np.log(1.0), size=512))
    recon_log, _ = double_quant_scales_log(scales, b2=256, b1q_bits=8)
    recon_lin, _ = double_quant_scales_linear(scales, b2=256, b1q_bits=4)
    rel_err_log = np.max(np.abs(scales - recon_log) / scales)
    rel_err_lin = np.max(np.abs(scales - recon_lin) / scales)
    assert rel_err_log < 0.02
    assert rel_err_lin > 0.50


def test_adaptive_pareto_dominates_fixed_and_dead_ends() -> None:
    w = generate_llm_weight_workload("llama3_mlp_up_proj", 7201)
    a1 = run_alg1_nf4_logscale_dq(w)
    a2 = run_alg2_nf4_adaptive_pareto_dq(w)
    d1 = run_d1_int4_uniform_single(w)
    d2 = run_d2_nf4_coarse_b512(w)
    d3 = run_d3_nf4_naive_4bit_linear_dq(w)
    assert a2.effective_bpw < a1.effective_bpw < d1.effective_bpw
    assert a2.sqnr_db > a1.sqnr_db
    assert a2.sqnr_db > d1.sqnr_db + 1.8
    assert a2.sqnr_db > d2.sqnr_db + 3.5
    assert a2.sqnr_db > d3.sqnr_db + 3.0


def test_zero_tensor_exact_handling() -> None:
    z = np.zeros((32, 128), dtype=np.float64)
    a1 = run_alg1_nf4_logscale_dq(z)
    a2 = run_alg2_nf4_adaptive_pareto_dq(z)
    assert a1.mse == 0.0 and a1.max_abs_err == 0.0
    assert a2.mse == 0.0 and a2.max_abs_err == 0.0


def test_deterministic_benchmarks() -> None:
    r1 = run_all_benchmarks()
    r2 = run_all_benchmarks()
    for a, b in zip(r1, r2):
        assert a["alg1"].sqnr_db == b["alg1"].sqnr_db
        assert a["alg2"].sqnr_db == b["alg2"].sqnr_db


def test_all_workloads_bpw_budget() -> None:
    for r in run_all_benchmarks():
        assert 4.0 < r["alg2"].effective_bpw < 4.12
        assert 4.10 < r["alg1"].effective_bpw < 4.14
