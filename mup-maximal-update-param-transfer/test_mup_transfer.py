"""Pytest suite for MuP-CoordTransfer (Maximal Update Parameterization width-scaling & transfer)."""

from __future__ import annotations

import pathlib
import re
import subprocess

import numpy as np

from sim import (
    ThreeLayerMLP,
    make_feature_learning_dataset,
    run_attention_scale_check,
    run_coordinate_check,
    run_lr_transfer_sweep,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def test_mup_coordinate_check_width_invariance() -> None:
    """muP hidden and readout updates remain Theta(1) across widths 64..2048."""
    cc = run_coordinate_check(widths=(64, 128, 256, 512, 1024, 2048), params=("mup",))
    mup = cc["mup"]
    assert abs(mup.slope_h2) < 0.05, f"Expected ~0 slope for muP Delta h2, got {mup.slope_h2}"
    assert abs(mup.slope_f) < 0.05, f"Expected ~0 slope for muP Delta f, got {mup.slope_f}"
    ratio_h2 = mup.delta_h2_rms[-1] / mup.delta_h2_rms[0]
    assert 0.85 <= ratio_h2 <= 1.15


def test_sp_logit_blowup_across_width() -> None:
    """Standard Parameterization exhibits positive blowup slope in both hidden and readout updates."""
    cc = run_coordinate_check(widths=(64, 128, 256, 512, 1024), params=("sp",))
    sp = cc["sp"]
    assert sp.slope_f > 0.60, f"Expected SP Delta f blowup slope > 0.60, got {sp.slope_f}"
    assert sp.slope_h2 > 0.15, f"Expected SP Delta h2 blowup slope > 0.15, got {sp.slope_h2}"
    assert sp.delta_f_rms[-1] > 5.0 * sp.delta_f_rms[0]


def test_ntk_lazy_feature_collapse() -> None:
    """NTK parameterization exhibits Theta(N^-0.5) hidden feature update collapse."""
    cc = run_coordinate_check(widths=(64, 128, 256, 512, 1024), params=("ntk",))
    ntk = cc["ntk"]
    assert -0.65 <= ntk.slope_h2 <= -0.40, f"Expected NTK Delta h2 slope near -0.5, got {ntk.slope_h2}"
    assert ntk.delta_h2_rms[-1] < 0.30 * ntk.delta_h2_rms[0]


def test_partial_mup_readout_blowup() -> None:
    """Scaling only hidden lr ~ 1/N while leaving SP readout still causes ~Theta(sqrt(N)) logit blowup."""
    cc = run_coordinate_check(widths=(64, 128, 256, 512, 1024), params=("partial_mup",))
    pm = cc["partial_mup"]
    assert abs(pm.slope_h2) < 0.10
    assert 0.35 <= pm.slope_f <= 0.60, f"Expected partial_mup Delta f slope near +0.5, got {pm.slope_f}"


def test_attention_scale_1_over_d_vs_1_over_sqrt_d() -> None:
    """muP 1/d_head attention scaling keeps logit updates Theta(1), while 1/sqrt(d_head) grows as +0.5."""
    attn = run_attention_scale_check(d_heads=(32, 64, 128, 256, 512, 1024, 2048))
    mup_a = attn["mup_1_over_d"]
    sp_a = attn["sp_1_over_sqrt_d"]
    assert abs(mup_a["slope_delta_logit"]) < 0.05
    assert 0.45 <= sp_a["slope_delta_logit"] <= 0.55
    assert mup_a["entropy"][-1] > sp_a["entropy"][-1] + 0.4


def test_zero_shot_lr_transfer_mup_beats_sp_and_ntk() -> None:
    """Zero-shot proxy-to-target LR transfer (64 -> 512) yields exact LR invariance and lowest loss under muP."""
    tr = run_lr_transfer_sweep(
        widths=(64, 128, 256, 512),
        lr_exponents=(-7, -6, -5, -4, -3, -2, -1),
        steps=20,
        seed=42,
    )
    assert tr["mup"]["transfer_gap_ratio"] <= 1.25
    assert tr["mup"]["lr_shift_ratio"] == 1.0
    assert tr["mup"]["transferred_loss_1024"] < 0.35 * tr["sp"]["transferred_loss_1024"]
    assert tr["mup"]["transferred_loss_1024"] < 0.15 * tr["ntk"]["transferred_loss_1024"]


def test_deterministic_reproducibility() -> None:
    """Identical seeds yield bitwise identical trajectories and losses."""
    X1, Y1 = make_feature_learning_dataset(seed=99)
    X2, Y2 = make_feature_learning_dataset(seed=99)
    assert np.array_equal(X1, X2) and np.array_equal(Y1, Y2)

    m1 = ThreeLayerMLP(16, 128, 4, param="mup", seed=17)
    m2 = ThreeLayerMLP(16, 128, 4, param="mup", seed=17)
    l1, h1, o1 = m1.train_step(X1, Y1, base_lr=0.03125)
    l2, h2, o2 = m2.train_step(X2, Y2, base_lr=0.03125)
    assert l1 == l2
    assert np.array_equal(h1, h2)
    assert np.array_equal(o1, o2)


def test_lean4_proofs_compile_clean_pure_init() -> None:
    """proofs.lean compiles with Lean 4 using pure Init only (no Mathlib, sorry, or axioms)."""
    lean_file = LAB_DIR / "proofs.lean"
    code = _strip_lean_comments(lean_file.read_text(encoding="utf-8"))
    assert "import Mathlib" not in code
    assert re.search(r"\bsorry\b", code) is None
    assert re.search(r"\baxiom\b", code) is None
    theorems = re.findall(r"^\s*theorem\s+\w+", code, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >=8 theorems, found {len(theorems)}"

    res = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(lean_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"Lean 4 failed:\n{res.stdout}\n{res.stderr}"
