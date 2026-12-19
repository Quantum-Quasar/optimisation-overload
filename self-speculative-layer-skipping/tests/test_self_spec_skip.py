"""Unit, numerical-parity, and graveyard-threshold tests for `self-speculative-layer-skipping`."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from model_roofline import (
    Llama70BHWConfig,
    build_layer_sensitivity_profile,
    exact_speculative_marginal,
    expected_accepted_tokens_chain,
    total_variation_distance,
)
from skip_policies import (
    LayerSkipLogitModel,
    evaluate_autoregressive,
    evaluate_eagle3_external,
    evaluate_naive_uniform_skip,
    evaluate_sens_skip_kvsync,
    evaluate_static_sens_skip,
    make_boundary_skip_mask,
    make_sensitivity_skip_mask,
)
from simulator import BATCH_SIZES, run_batch_sweep, run_graveyard_sweeps


def test_exact_rejection_sampling_preservation():
    """Verify TVD(p_spec, p_target) == 0.0 (to FP64 eps) across random distributions."""
    rng = np.random.default_rng(777)
    for _ in range(50):
        p = rng.dirichlet(np.ones(64) * 0.5)
        q = rng.dirichlet(np.ones(64) * 0.5)
        p_spec, alpha, tvd_err = exact_speculative_marginal(p, q)
        assert tvd_err < 1e-14
        assert np.allclose(p_spec, p, atol=1e-14)
        assert abs(alpha - (1.0 - total_variation_distance(p, q))) < 1e-14


def test_zero_extra_weight_hbm_concurrency_advantage():
    """Verify self-speculative skipping uses 0 extra weights and doubles max batch on 80GB H100."""
    hw = Llama70BHWConfig()
    max_self = hw.max_batch_size(0.0)
    max_eagle = hw.max_batch_size(hw.eagle3_draft_weights_gb)
    assert max_self == 12
    assert max_eagle == 6
    assert max_self == 2 * max_eagle


def test_u_shaped_sensitivity_and_boundary_protection():
    """Verify early/late 4 layers have strictly higher sensitivity and are protected by SensSkip."""
    sens = build_layer_sensitivity_profile(num_layers=80, seed=42)
    assert np.min(sens[:4]) > 2.5 * np.max(sens[10:70])
    assert np.min(sens[76:]) > 2.5 * np.max(sens[10:70])

    mask_60 = make_sensitivity_skip_mask(sens, skip_fraction=0.60, protect_boundary=4)
    assert int(np.sum(mask_60)) == 48
    assert not np.any(mask_60[:4])
    assert not np.any(mask_60[76:])


def test_sens_skip_kvsync_dominates_naive_and_avoids_high_batch_inversion():
    """Verify SensSkip-KVSync beats AR and Naive Uniform across B=1..256 with 0 drift."""
    sweep = run_batch_sweep(batch_sizes=BATCH_SIZES, seed=42)
    for b, pols in sweep.items():
        for res in pols.values():
            assert res.exact_rej_tvd < 1e-13
        rs = pols["sens_kvsync"]
        rn = pols["naive_uniform"]
        assert rs.extra_weights_gb == 0.0
        assert rs.missing_kv_layers_per_tok == 0
        assert rs.kv_drift_tvd_32steps == 0.0
        assert rs.speedup_vs_ar >= 1.0
        assert rs.speedup_vs_ar > rn.speedup_vs_ar

    # B=1 strong speedup; B=128/256 beats inverted Static SensSkip
    assert sweep[1]["sens_kvsync"].speedup_vs_ar > 1.60
    assert sweep[128]["static_sens"].speedup_vs_ar < 1.0
    assert sweep[128]["sens_kvsync"].speedup_vs_ar > 1.20
    assert sweep[1]["sens_kvsync"].gamma > sweep[64]["sens_kvsync"].gamma


def test_graveyard_breaks_at_thresholds():
    """Verify all 3 graveyard failure modes trigger at their exact thresholds."""
    g = run_graveyard_sweeps(seed=42)
    # G1: Boundary / naive uniform skipping
    assert g.boundary_4each_alpha < 0.30
    assert g.naive_uniform_b1_speedup < 0.50
    # G2: Dropping KV backfill
    assert g.no_backfill_breaks_at_step <= 5
    assert g.no_backfill_tvd_32steps > 0.30
    assert g.fused_backfill_tvd_32steps == 0.0
    # G3: High-batch speedup inversion
    assert g.static_sens_b_star < 96
    assert g.static_sens_speedup_at_b_star < 1.0
    assert g.static_sens_speedup_at_b128 < 1.0
    assert g.sens_kvsync_speedup_at_b128 > 1.20


def test_claim_json_canonical_schema():
    """Verify claim.json conforms to canonical v1 schema with >=3 NOT_PROMISING claims."""
    data = json.loads((LAB_DIR / "claim.json").read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.0"
    assert data["lab"] == "self-speculative-layer-skipping"
    assert "verify_command" in data
    assert "exactness_contract" in data
    not_prom = [c for c in data["claims"] if c["verdict"] == "NOT_PROMISING"]
    assert len(not_prom) >= 3


def test_lean_proofs_compile_cleanly():
    """Verify proofs.lean compiles cleanly with Lean 4 (0 sorry, 0 Mathlib)."""
    proofs_path = LAB_DIR / "proofs.lean"
    src = proofs_path.read_text(encoding="utf-8")
    assert "import Mathlib" not in src
    assert "sorry" not in src
    lean_bin = os.path.expanduser("~/.elan/bin/lean")
    if not os.path.exists(lean_bin):
        lean_bin = shutil.which("lean") or "lean"
    proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean failed: {proc.stdout}\n{proc.stderr}"
