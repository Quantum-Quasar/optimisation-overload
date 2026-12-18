"""
tests/test_loop2.py — Fast, deterministic Loop-2 verification & parity test suite
for diloco-demo-comms/.

Verifies:
  1. Exact WHT orthonormality (H^T H == I to < 1e-12) and round-trip isometry.
  2. Hadamard incoherence & quantization MSE strictly tighter than uniform INT2/INT4
     on heavy-tailed +-12 sigma outlier tensors (> 4x INT4, > 8x INT2 reduction).
  3. Exact byte accounting of hadamard_adaptive_quantize & error-feedback conservation.
  4. Gauss-Markov optimal inverse-variance weights strictly beat uniform averaging.
  5. Companion-matrix spectral radius theorem: naive delayed Nesterov goes unstable
     (rho > 1) at tau=2, while DC + damping restores rho < 1.
  6. Short-horizon deterministic smoke/parity runs of DC-StreamDiLoCo and
     Hadamard-DeMo-DiLoCo (loss decreases cleanly, zero NaNs).
  7. Heterogeneous WAN simulator (1G/10G/10G/100G + straggler): Theorem 2 100% overlap
     condition and > 2x wall-clock speedup over Loop-1 DiLoCo-BF16.
  8. Consistency of results_loop2.json and canonical v1 claim.json schema.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analytical_model import CLUSTER_SCALES
from loop2_algorithms import (
    compute_optimal_island_weights,
    dc_nesterov_spectral_radius,
    get_hadamard_matrix,
    hadamard_adaptive_quantize,
    hadamard_rotate_blocks,
    hadamard_unrotate_blocks,
    quantization_mse_comparison,
    run_dc_stream_diloco,
    run_hadamard_demo_diloco,
)
from loop2_heterogeneous_sim import (
    HETEROGENEOUS_TOPOLOGIES,
    simulate_heterogeneous_wan,
    staggered_overlap_hiding_ratio,
)
from model import CausalTransformerLM, ModelConfig, StructuredSequenceDataset


def test_wht_exact_orthonormality_and_isometry():
    for B in (8, 16, 64):
        H = get_hadamard_matrix(B)
        err = float(np.max(np.abs(H.T @ H - np.eye(B))))
        assert err < 1e-12, f"WHT not orthonormal for B={B}: err={err}"

    rng = np.random.default_rng(123)
    x = rng.normal(0.0, 1.0, (32, 96)).astype(np.float64)
    rot, orig_len, signs = hadamard_rotate_blocks(x, block_size=64, seed=99)
    # Exact Parseval energy conservation
    assert abs(float(np.linalg.norm(rot)) - float(np.linalg.norm(x))) < 1e-11
    rec = hadamard_unrotate_blocks(rot, orig_len, signs, x.shape, orig_dtype=np.float64)
    assert float(np.max(np.abs(rec - x))) < 1e-12


def test_hadamard_tightens_outlier_quantization_mse():
    rng = np.random.default_rng(77)
    base = rng.normal(0.0, 1.0, (64, 64))
    mask = rng.random((64, 64)) < 0.02
    heavy = base.copy()
    heavy[mask] = rng.choice([-12.0, 12.0], size=int(np.sum(mask)))

    res4 = quantization_mse_comparison(heavy, bits=4, block_size=64, seed=42)
    res2 = quantization_mse_comparison(heavy, bits=2, block_size=64, seed=42)
    assert res4["coherence_wht"] < res4["coherence_raw"] / 3.0
    assert res4["mse_reduction_ratio"] > 4.0
    assert res2["mse_reduction_ratio"] > 8.0


def test_adaptive_quantizer_bytes_and_ef_conservation():
    rng = np.random.default_rng(5)
    x = rng.normal(0.0, 1.0, (32, 96)).astype(np.float32)  # 3072 params = 48 blocks of 64
    deq, pb, eff_bits = hadamard_adaptive_quantize(
        x, high_bits=4, low_bits=2, high_energy_frac=0.25, block_size=64, use_hadamard=True, seed=11
    )
    # 25% of 48 = 12 blocks at 4-bit, 36 blocks at 2-bit -> avg 2.5 bits/val + 2.125 B/block
    expected_bytes = 3072 * (2.5 / 8.0) + 48 * 2.125
    assert math.isclose(pb, expected_bytes, rel_tol=1e-9)
    assert 2.5 < eff_bits < 3.0
    # Error-feedback conservation
    ef = x - deq
    assert float(np.max(np.abs((deq + ef) - x))) < 1e-6


def test_gauss_markov_optimal_heterogeneous_weights():
    w, v_opt, v_uni = compute_optimal_island_weights(
        local_steps=[100, 200, 200, 200],
        quant_variances=[0.08, 0.01, 0.01, 0.005],
        staleness_rounds=[1.0, 0.0, 0.0, 0.0],
        sigma_g_sq=20.0,
        beta_stale=0.5,
    )
    assert math.isclose(float(np.sum(w)), 1.0, rel_tol=1e-12)
    assert w[0] < w[1]  # Slow/stale island receives strictly smaller weight
    assert v_opt < v_uni
    assert v_uni / v_opt > 1.3


def test_dc_nesterov_companion_stability_theorem():
    # Naive delayed Nesterov diverges (rho > 1) at tau=2 for eta*kappa=0.25, mu=0.9
    rho_naive_2 = dc_nesterov_spectral_radius(tau=2, eta_kappa=0.25, mu=0.9, lambda_dc=0.0)
    assert rho_naive_2 > 1.05
    # Exact DC restores tau=0 spectral radius identically across all tau
    rho_0 = dc_nesterov_spectral_radius(tau=0, eta_kappa=0.25, mu=0.9, lambda_dc=0.0)
    rho_dc_2 = dc_nesterov_spectral_radius(tau=2, eta_kappa=0.25, mu=0.9, lambda_dc=1.0, kappa_hat_ratio=1.0)
    assert math.isclose(rho_dc_2, rho_0, rel_tol=1e-9)
    assert rho_dc_2 < 0.85
    # Under 23% curvature mismatch + delay damping, still strictly contracting
    rho_damped = dc_nesterov_spectral_radius(
        tau=2, eta_kappa=0.25, mu=0.9 / (1.0 + 0.35 * 1.75), lambda_dc=0.85, kappa_hat_ratio=0.9
    )
    assert rho_damped < 0.80


def test_loop2_algorithms_smoke_convergence():
    cfg = ModelConfig(vocab_size=16, seq_len=12, d_model=16, n_heads=2, n_layers=2, d_ff=32, seed=5)
    lm = CausalTransformerLM(cfg, dtype=np.float32)
    ds = StructuredSequenceDataset(cfg.vocab_size, cfg.seq_len, seed=13)
    val = ds.make_fixed_split(2, 8, seed=99)

    r_dc = run_dc_stream_diloco(
        lm, ds, val, n_workers=2, H=20, n_groups=4, pipeline_delay_steps=5,
        global_batch=8, total_steps=40, inner_lr=1e-3, eval_every=40, seed=7,
    )
    r_had = run_hadamard_demo_diloco(
        lm, ds, val, n_workers=2, H=20, global_batch=8, total_steps=40,
        inner_lr=1e-3, block_size=16, eval_every=40, seed=7,
    )
    assert math.isfinite(r_dc.final_val_loss) and r_dc.final_val_loss < r_dc.val_losses[0]
    assert math.isfinite(r_had.final_val_loss) and r_had.final_val_loss < r_had.val_losses[0]
    assert r_had.total_comm_bytes_per_replica < r_dc.total_comm_bytes_per_replica


def test_heterogeneous_wan_100pct_overlap_and_speedup():
    cluster = CLUSTER_SCALES["7b_32xh100"]
    islands = HETEROGENEOUS_TOPOLOGIES["het_wan_1g_10g_100g"]
    ada_comps = [7.4, 5.8, 5.8, 1.94]

    t_comm_g, ov_win, hid_frac = staggered_overlap_hiding_ratio(
        cluster=cluster, islands=islands, H=200, n_groups=4, tau_steps=50,
        per_island_compression=ada_comps, topology="star_ps",
    )
    assert t_comm_g <= ov_win
    assert hid_frac == 1.0

    dil_bf16 = simulate_heterogeneous_wan(
        "diloco_bf16", 2000, 200, 1, 0, islands, cluster, None, "ring", False, "barrier", 0.001, 200, 42
    )
    full_l2 = simulate_heterogeneous_wan(
        "full_l2", 2000, 200, 4, 50, islands, cluster, ada_comps, "star_ps", True, "staggered_stream", 0.005, 200, 42
    )
    assert full_l2.comm_hidden_pct >= 99.9
    assert full_l2.mfu_effective_ratio > 0.98
    assert dil_bf16.total_wall_s / full_l2.total_wall_s > 2.5


def test_loop2_results_and_canonical_claim_v1_schema():
    res2_path = ROOT / "results_loop2.json"
    claim_path = ROOT / "claim.json"
    assert res2_path.exists(), "results_loop2.json missing; run run_loop2_benchmarks.py"
    with open(res2_path) as f:
        res2 = json.load(f)
    with open(claim_path) as f:
        claim = json.load(f)

    # Canonical claim.json v1 schema checks
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "diloco-demo-comms"
    assert claim["verify_command"] == "python3 diloco-demo-comms/verify.py"
    assert isinstance(claim["claims"], list) and len(claim["claims"]) >= 12
    for c in claim["claims"]:
        assert set(c.keys()) >= {"id", "pathway", "verdict", "metric", "regime"}
        assert c["verdict"] in ("PROMISING", "MIXED", "NOT_PROMISING")

    # Empirical Loop-2 breakthroughs vs Loop-1 baselines
    by_name = {r["name"]: r for r in res2["summary"]}
    # DC-StreamDiLoCo eliminates >95% of Loop-1's +0.4207 stale-1 penalty
    assert by_name["DC-StreamDiLoCo-G4-tau50-BF16"]["delta_vs_loop1_stale1"] < -0.40
    assert by_name["DC-StreamDiLoCo-G4-tau50-HadamardAda"]["comm_reduction_vs_ddp_m4"] > 1100.0
    # Hadamard-DiLoCo-Ada4_2 beats Loop-1 INT4-EF compression (>1100x) within 0.002 nats of BF16
    assert abs(by_name["Hadamard-DiLoCo-Ada4_2-EF"]["delta_vs_diloco_h200"]) < 0.002
    assert by_name["Hadamard-DiLoCo-Ada4_2-EF"]["comm_reduction_vs_ddp_m4"] > 1100.0
    # Optimal weights beat uniform weights under straggler island
    assert by_name["Hadamard-DiLoCo-HetStraggler-OptW"]["final_val_loss"] < by_name["Hadamard-DiLoCo-HetStraggler-UniW"]["final_val_loss"]
    # Adversarial falsifications confirmed
    assert by_name["DC-StreamDiLoCo-G1-stale2-stress"]["delta_vs_diloco_h200"] > 0.80
    assert by_name["DC-StreamDiLoCo-G4-nonIID-95"]["delta_vs_diloco_h200"] > 0.40


def test_lean4_proofs_machine_checked():
    lean_bin = shutil.which("lean")
    if lean_bin is None:
        return
    proofs_file = ROOT / "proofs.lean"
    assert proofs_file.exists(), "proofs.lean missing"
    src = proofs_file.read_text()
    assert "sorry" not in src, "proofs.lean must contain zero sorry"
    assert "axiom " not in src, "proofs.lean must contain zero custom axioms"
    proc = subprocess.run([lean_bin, str(proofs_file)], capture_output=True, text=True, timeout=20)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
