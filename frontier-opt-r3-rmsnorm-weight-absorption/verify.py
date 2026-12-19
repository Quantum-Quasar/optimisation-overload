"""
Full verification suite for frontier-opt-r3-rmsnorm-weight-absorption.
Checks:
  1. Pure Lean 4 compilation (zero Mathlib, zero sorry, zero custom axioms, >=10 theorems)
  2. Exact FP64 parity (< 1e-12) for RMSNorm absorbed, RMSNorm absorbed+postponed,
     and LayerNorm folded+postponed
  3. Zero-mean property of folded LayerNorm projection weights (< 1e-15)
  4. Exact FLOP & HBM elimination metrics on d_out < d_in and epilogue-folded shapes
  5. Adversarial failure-mode reproduction (d_out > d_in regression, DC-offset cancellation,
     naive variance cancellation, illegal SiLU folding)
Exits 0 on full PASS.
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from sim import (
    EfficiencyMetrics,
    ParityMetrics,
    fold_layernorm_weights,
    run_full_benchmark,
)

ROOT = Path(__file__).resolve().parent


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def check_lean_proofs() -> int:
    proofs_path = ROOT / "proofs.lean"
    code = _strip_lean_comments(proofs_path.read_text(encoding="utf-8"))

    assert "import Mathlib" not in code, "Forbidden Mathlib import found"
    assert not re.search(r"\bsorry\b", code), "Forbidden sorry found"
    assert not re.search(r"^\s*axiom\b", code, re.MULTILINE), "Forbidden custom axiom found"

    public_theorems = re.findall(r"^theorem\s+(\w+)", code, re.MULTILINE)
    assert len(public_theorems) >= 10, f"Expected >=10 theorems, found {len(public_theorems)}"

    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(proofs_path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean compilation failed:\n{proc.stdout}\n{proc.stderr}"
    return len(public_theorems)


def check_zero_mean_folded_weights() -> None:
    rng = np.random.default_rng(77)
    W = rng.standard_normal((64, 256), dtype=np.float64)
    b = rng.standard_normal((64,), dtype=np.float64)
    gamma = rng.uniform(0.5, 2.0, size=(256,))
    beta = rng.standard_normal((256,))
    W_cent, _ = fold_layernorm_weights(W, b, gamma, beta)
    max_row_mean = float(np.max(np.abs(np.mean(W_cent, axis=1))))
    assert max_row_mean < 1e-15, f"Folded LayerNorm weights not zero-mean: {max_row_mean:.3e}"


def main() -> int:
    t0 = time.perf_counter()

    n_theorems = check_lean_proofs()
    check_zero_mean_folded_weights()

    report = run_full_benchmark(seed=42, T=64, d_in=512, d_out=128)
    parity_map = {p.name: p for p in report["parity"]}
    for name, p in parity_map.items():
        assert isinstance(p, ParityMetrics)
        assert p.rel_frob_err < 1e-12, f"{name} failed <1e-12 parity: {p.rel_frob_err:.3e}"

    eff_list: list[EfficiencyMetrics] = report["efficiency"]
    eff_map = {(e.shape_name, e.norm_type): e for e in eff_list}
    gqa_rms = eff_map[("GQA K/V Proj (8192->1024)", "RMSNorm")]
    gqa_ln = eff_map[("GQA K/V Proj (8192->1024)", "LayerNorm")]
    moe_rms = eff_map[("MoE Router (8192->64)", "RMSNorm")]
    ep_rms = eff_map[("FP8 Epilogue-Folded (8192->8192)", "RMSNorm")]
    lm_bad = eff_map[("LM Head (8192->128256) [BAD]", "RMSNorm")]

    assert abs(gqa_rms.elem_flops_saved_pct - 93.75) < 1e-6
    assert abs(gqa_ln.elem_flops_saved_pct - 96.875) < 1e-6
    assert abs(moe_rms.elem_flops_saved_pct - 99.609375) < 1e-4
    assert abs(ep_rms.elem_flops_saved_pct - 100.0) < 1e-9
    assert gqa_rms.hbm_bytes_saved_pct > 33.3
    assert lm_bad.elem_flops_saved_pct < -600.0  # confirms d_out > d_in regression

    adv = report["adversarial"]
    assert adv["dc_offset_cancel"].rel_frob_err > 1e-7
    assert adv["naive_var_cancel"].rel_frob_err > 1.0
    assert adv["illegal_silu_fold"].rel_frob_err > 0.05

    elapsed = time.perf_counter() - t0
    print(
        f"PASS | Lean4={n_theorems} theorems | "
        f"RMSNorm-Post err={parity_map['RMSNorm Absorbed+Postponed'].rel_frob_err:.2e} | "
        f"LayerNorm-Fold err={parity_map['LayerNorm Folded+Postponed'].rel_frob_err:.2e} | "
        f"GQA-KV FLOP save={gqa_rms.elem_flops_saved_pct:.2f}% (LN {gqa_ln.elem_flops_saved_pct:.2f}%) | "
        f"HBM save={gqa_rms.hbm_bytes_saved_pct:.2f}% | elapsed={elapsed:.2f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
