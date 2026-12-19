"""Standalone verification suite for frontier-opt-r10-oss-smoothquant-migration-opt.

Verifies:
1. Pure Lean 4 Init proofs (`proofs.lean` compiles with >=12 theorems, 0 Mathlib, 0 sorry, 0 axioms).
2. Exact FP32 pre-quantization algebraic equivalence after LayerNorm fusion (< 1e-12).
3. Exact `alpha = 0.5` minimax per-channel dynamic-range balance (`max|rx/s - rw*s| < 1e-12`).
4. `> 10x` W8A8 INT8 output MSE reduction over naive per-tensor W8A8 on 100x outlier channels.
5. Zero extra runtime FLOPs after LayerNorm fusion (`fused_flops == baseline_flops`).
6. Dead-channel safety clamp (`min_scale = 1e-5`) prevents NaN/Inf.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import numpy as np

from sim import (
    compute_smoothquant_scales,
    fuse_smoothquant_into_layernorm,
    make_llm_outlier_layer,
    run_smoothquant_benchmark,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = "/home/spark/.elan/bin/lean"


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def verify_lean_proofs() -> int:
    lean_file = LAB_DIR / "proofs.lean"
    code_only = _strip_lean_comments(lean_file.read_text(encoding="utf-8"))

    if re.search(r"^\s*import\s+Mathlib", code_only, re.MULTILINE):
        raise AssertionError("proofs.lean must not import Mathlib")
    if re.search(r"\bsorry\b", code_only):
        raise AssertionError("proofs.lean must not contain sorry")
    if re.search(r"^\s*axiom\b", code_only, re.MULTILINE):
        raise AssertionError("proofs.lean must not declare custom axioms")

    theorems = re.findall(r"^\s*theorem\s+(\w+)", code_only, re.MULTILINE)
    if len(theorems) < 12:
        raise AssertionError(f"Expected >=12 theorems in proofs.lean, found {len(theorems)}")

    res = subprocess.run(
        [LEAN_BIN, str(lean_file)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise AssertionError(f"Lean 4 verification failed:\n{res.stdout}\n{res.stderr}")
    return len(theorems)


def verify_dead_channel_safety() -> None:
    H, params = make_llm_outlier_layer(tokens=32, d_in=32, d_out=32, num_outlier_channels=2, seed=9)
    X = H.copy()
    X[:, 0] = 0.0  # Dead activation channel
    W = params.W.copy()
    W[1, :] = 0.0  # Dead weight channel
    scales = compute_smoothquant_scales(X, W, alpha=0.5, min_scale=1e-5)
    assert np.all(np.isfinite(scales)) and np.all(scales >= 1e-5)
    fused = fuse_smoothquant_into_layernorm(params, scales)
    assert np.all(np.isfinite(fused.gamma)) and np.all(np.isfinite(fused.W))


def main() -> int:
    n_theorems = verify_lean_proofs()
    verify_dead_channel_safety()

    res = run_smoothquant_benchmark(tokens=512, d_in=512, d_out=512, seed=42)
    m05 = res["alpha05"]
    best = res["best"]

    assert m05.fp32_fusion_max_err < 1e-12, f"FP32 equivalence broken: {m05.fp32_fusion_max_err}"
    assert res["alpha05_channel_balance_err"] < 1e-12, "alpha=0.5 minimax balance violated"
    assert abs(m05.act_max_range - m05.weight_max_range) < 1e-10
    assert m05.mse_reduction_vs_naive > 10.0, f"Expected >10x MSE reduction, got {m05.mse_reduction_vs_naive:.2f}x"
    assert best.alpha == 0.5, f"Expected alpha=0.5 to be global minimum, got {best.alpha}"
    assert m05.runtime_flops == res["base_flops"]
    assert res["unfused_flops"] - res["base_flops"] == 512 * 512

    print(
        f"PASS: Lean 4 ({n_theorems} theorems, 0 sorry, 0 Mathlib) | "
        f"FP32 fusion err={m05.fp32_fusion_max_err:.2e} | "
        f"alpha=0.5 balance err={res['alpha05_channel_balance_err']:.2e} "
        f"(max|X'|={m05.act_max_range:.2f} == max|W'|={m05.weight_max_range:.2f}) | "
        f"W8A8 MSE: {res['naive_mse']:.5f} -> {m05.w8a8_mse:.5f} ({m05.mse_reduction_vs_naive:.1f}x reduction) | "
        f"Extra runtime FLOPs=0"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
