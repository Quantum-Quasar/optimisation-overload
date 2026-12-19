"""Unit and parity tests for zkml-snark-quantized-inference."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulator import (
    MLPShape,
    build_mlp_weights,
    compute_pareto_frontier,
    quantized_mlp_forward_and_prove,
    snark_prover_cost_model,
)


def test_lasso_16bit_zero_constraint_violations_and_128x_table_reduction() -> None:
    weights = build_mlp_weights(MLPShape(), seed=101)
    out = quantized_mlp_forward_and_prove(weights, bit_width=16, limbs=2)
    assert out["constraint_violations"] == 0
    assert out["subtable_rows"] == 512
    assert out["monolithic_table_rows"] == 65536
    assert out["rel_l2_err"] < 2e-3


def test_lasso_12bit_and_8bit_zero_violations() -> None:
    weights = build_mlp_weights(MLPShape(), seed=102)
    for b, c in [(8, 1), (8, 2), (12, 2), (16, 4)]:
        out = quantized_mlp_forward_and_prove(weights, bit_width=b, limbs=c)
        assert out["constraint_violations"] == 0


def test_pareto_frontier_monotonic_tradeoff() -> None:
    res = compute_pareto_frontier(MLPShape(), target_rel_l2_err=0.01, seed=2026)
    frontier = res["pareto_frontier"]
    assert len(frontier) >= 3
    for i in range(len(frontier) - 1):
        assert frontier[i]["prover_cost"] <= frontier[i + 1]["prover_cost"]
        assert frontier[i]["rel_l2_err"] >= frontier[i + 1]["rel_l2_err"]


def test_f1_bit_decomp_and_f2_monolithic_prover_cost_blowup() -> None:
    shape = MLPShape()
    f1 = snark_prover_cost_model(shape, bit_width=16, limbs=1, scheme="f1_bit_decomp_r1cs")
    f2 = snark_prover_cost_model(shape, bit_width=16, limbs=1, scheme="f2_monolithic_halo2")
    lasso = snark_prover_cost_model(shape, bit_width=16, limbs=2, scheme="lasso")
    assert f1["prover_cost"] >= 8.0 * lasso["prover_cost"]
    assert f2["prover_cost"] >= 4.0 * lasso["prover_cost"]


def test_f3_int4_accuracy_collapse() -> None:
    weights = build_mlp_weights(MLPShape(), seed=2026)
    f3 = quantized_mlp_forward_and_prove(weights, bit_width=4, limbs=1)
    assert f3["rel_l2_err"] > 0.30
