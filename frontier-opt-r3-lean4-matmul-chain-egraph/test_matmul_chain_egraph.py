"""Pytest suite for the Lean 4 Formally Verified Matrix-Chain Association Optimizer."""

from pathlib import Path
import re
import subprocess

import numpy as np
import pytest

import sim

ROOT = Path(__file__).resolve().parent
PROOFS_FILE = ROOT / "proofs.lean"
LEAN_BIN = Path("/home/spark/.elan/bin/lean")


def test_lean4_proofs_compile_pure_init() -> None:
    src = PROOFS_FILE.read_text(encoding="utf-8")
    stripped = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    stripped = re.sub(r"--.*", "", stripped)

    assert not re.search(r"\bimport\s+Mathlib\b", stripped)
    assert not re.search(r"\bsorry\b", stripped)
    assert not re.search(r"^\s*axiom\b", stripped, flags=re.MULTILINE)

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", stripped, flags=re.MULTILINE)
    assert len(theorems) >= 12

    proc = subprocess.run(
        [str(LEAN_BIN), str(PROOFS_FILE)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_dp_matches_brute_force_on_5mat_chain() -> None:
    dims = [12, 5, 20, 4, 15, 7]
    opt_macs, opt_tree = sim.dp_optimal_chain(dims)
    chk_macs, rows, cols = sim.tree_macs(opt_tree, dims)
    assert opt_macs == chk_macs
    assert (rows, cols) == (12, 7)

    # Enumerate all Catalan(4) = 14 parenthesizations and verify DP is exact global minimum
    def all_trees(i: int, j: int):
        if i == j:
            return [i]
        out = []
        for k in range(i, j):
            for l in all_trees(i, k):
                for r in all_trees(k + 1, j):
                    out.append((l, r))
        return out

    all_costs = [sim.tree_macs(t, dims)[0] for t in all_trees(0, len(dims) - 2)]
    assert len(all_costs) == 14
    assert opt_macs == min(all_costs)


def test_exact_integer_associativity_parity() -> None:
    rng = np.random.default_rng(77)
    dims = [8, 12, 5, 10, 6]
    mats = [rng.integers(-5, 6, size=(dims[i], dims[i + 1]), dtype=np.int64) for i in range(4)]
    _, opt_tree = sim.dp_optimal_chain(dims)
    left_tree = (((0, 1), 2), 3)
    right_tree = (0, (1, (2, 3)))

    y_opt = sim.eval_tree(opt_tree, mats)
    y_left = sim.eval_tree(left_tree, mats)
    y_right = sim.eval_tree(right_tree, mats)
    assert np.array_equal(y_opt, y_left)
    assert np.array_equal(y_opt, y_right)


def test_linear_attention_32x_collapse() -> None:
    res = sim.bench_linear_attention(seq_len=2048, head_dim=64)
    assert res.optimized_expr == "(Q @ (KT @ V))"
    assert res.flop_speedup_x == pytest.approx(32.0, abs=1e-9)
    assert res.wall_speedup_x > 3.0
    assert res.max_abs_err_fp64 < 1e-12


def test_lora_forward_65x_collapse() -> None:
    res = sim.bench_lora_forward(batch_tokens=1024, d_model=2048, rank=16)
    assert res.optimized_expr == "((x @ B) @ A)"
    assert res.flop_speedup_x == pytest.approx(65.0, abs=1e-9)
    assert res.wall_speedup_x > 3.0
    assert res.max_abs_err_fp64 < 1e-12


def test_mla_projection_16x_collapse() -> None:
    res = sim.bench_mla_projection(seq_len=2048, d_latent=128, d_head_total=2048)
    assert res.optimized_expr == "(x @ (W_UQ @ W_UKT))"
    assert res.flop_speedup_x == pytest.approx(16.0, abs=1e-9)
    assert res.wall_speedup_x > 3.0
    assert res.max_abs_err_fp64 < 1e-12


def test_transformer_6mat_subgraph_dp() -> None:
    res = sim.bench_transformer_6mat_subgraph()
    assert res.flop_speedup_x > 18.0
    assert res.wall_speedup_x > 3.0
    assert res.max_abs_err_fp64 < 1e-12
    assert res.optimized_flops < res.baseline_flops


def test_graveyard_diagnostics_thresholds() -> None:
    diag = sim.run_graveyard_diagnostics()
    assert diag["always_right_lora_blowup_x"] == pytest.approx(65.0, abs=1e-9)
    assert diag["always_left_lin_attn_blowup_x"] == pytest.approx(64.0, abs=1e-9)
    assert diag["greedy_smallest_pair_over_dp_x"] > 9.9


def test_dp_determinism() -> None:
    dims = [2048, 128, 2048, 64, 2048, 64, 256]
    assert sim.dp_optimal_chain(dims) == sim.dp_optimal_chain(dims)
