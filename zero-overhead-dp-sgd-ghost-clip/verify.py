"""Deterministic verification entrypoint for `zero-overhead-dp-sgd-ghost-clip/`.

Exits 0 on PASS, non-zero on FAIL. Zero wall-clock assertions.
Checks:
  1. Pure Lean 4.36.0 core proofs (`proofs.lean`, 0 sorry, 0 custom axioms, >= 12 theorems).
  2. Exact FP64 parity (< 1e-12) for Novel Algorithm 1 (`FusedGhostClip-AdaptiveNorm`).
  3. Exact FP64 parity (< 1e-12) for Novel Algorithm 2 (`Microbatch-LoRA-GhostDP`),
     in both Ghost Gram and Direct LoRA microbatch modes.
  4. Exact HBM memory reduction certificates (512x single-layer, 65536x stack,
     1024x vs F2 unbounded Ghost Gram at T=2048).
  5. Falsification of F1, F2, F3 (16x variance blowup), and F4 (64.38x noise variance tax).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (  # noqa: E402
    compute_exact_subsampled_rdp_epsilon,
    compute_naive_strong_composition_epsilon,
    run_all_benchmarks,
    transformer_layer_dp_memory_gb,
)


def _strip_lean_comments(text: str) -> str:
    text = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    text = re.sub(r"--[^\n]*", "", text)
    return text


def check_lean_proofs() -> tuple[int, int]:
    lean_file = LAB_DIR / "proofs.lean"
    assert lean_file.exists(), "Missing proofs.lean"
    code = _strip_lean_comments(lean_file.read_text(encoding="utf-8"))

    # Ensure zero sorry and zero custom axiom in code
    assert re.search(r"\bsorry\b", code) is None, "Found `sorry` in proofs.lean"
    assert re.search(r"^\s*axiom\b", code, re.MULTILINE) is None, "Found custom `axiom` in proofs.lean"

    theorems = re.findall(r"^\s*theorem\s+[A-Za-z0-9_]+", code, re.MULTILINE)
    assert len(theorems) >= 12, f"Expected >= 12 theorems, found {len(theorems)}"

    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    assert os.path.exists(lean_bin), f"Lean binary not found at {lean_bin}"
    proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems), 0


def main() -> int:
    n_theorems, n_sorry = check_lean_proofs()
    res = run_all_benchmarks(seed=20261218)

    # Gate 1: Exact FP64 parity (< 1e-12)
    assert res["algo1_norm_max_abs_err"] < 1e-12, f"Algo 1 norm err too high: {res['algo1_norm_max_abs_err']}"
    assert res["algo1_grad_max_abs_err"] < 1e-12, f"Algo 1 grad err too high: {res['algo1_grad_max_abs_err']}"
    assert res["algo2_direct_grad_max_abs_err"] < 1e-12, f"Algo 2 direct grad err: {res['algo2_direct_grad_max_abs_err']}"
    assert res["algo2_ghost_grad_max_abs_err"] < 1e-12, f"Algo 2 ghost grad err: {res['algo2_ghost_grad_max_abs_err']}"
    assert res["algo2_norm_max_abs_err"] < 1e-12, f"Algo 2 norm err: {res['algo2_norm_max_abs_err']}"

    # Gate 2: HBM memory reduction & F1/F2 falsifications
    assert res["mem_short_t128_f1_stack_gb"] == 512.0
    assert res["mem_short_t128_algo1_vs_f1_layer_x"] == 512.0
    assert res["mem_short_t128_algo1_vs_f1_stack_x"] == 65536.0
    assert res["mem_short_t128_algo2_vs_f1_stack_x"] == 1048576.0
    assert res["mem_long_t2048_f2_unbounded_ghost_gb"] == 2.0
    assert res["mem_long_t2048_algo2_vs_f2_x"] == 1024.0

    # Verify exact crossover boundary T=257 for LoRA (r=16, d=4096)
    mem_t256 = transformer_layer_dp_memory_gb(64, 256, 4096, 32, 4, 16, 4)
    mem_t257 = transformer_layer_dp_memory_gb(64, 257, 4096, 32, 4, 16, 4)
    assert abs(mem_t256["f2_unbounded_ghost_gb"] / 16.0 - mem_t256["algo2_microbatch_lora_peak_gb"]) < 1e-12
    assert (mem_t257["f2_unbounded_ghost_gb"] / 16.0) > mem_t257["algo2_microbatch_lora_peak_gb"]

    # Gate 3: F3 per-microbatch noise injection variance blowup (~16x at K=16)
    assert 14.0 <= res["f3_k16_empirical_var_ratio"] <= 18.0, (
        f"Expected ~16x variance blowup for F3, got {res['f3_k16_empirical_var_ratio']}"
    )

    # Gate 4: Exact Poisson-subsampled RDP vs F4 Strong Composition
    assert res["rdp_eps_at_sigma1_q001_s10k"] < 7.0
    assert res["f4_strong_comp_eps_at_sigma1_q001_s10k"] > 1000.0
    assert res["sigma_req_eps3_rdp"] < 1.75
    assert res["sigma_req_eps3_f4"] > 13.0
    assert res["sigma_var_saving_vs_f4_x"] > 60.0

    # Sanity monotonicity check on RDP accounting
    eps_s1, _ = compute_exact_subsampled_rdp_epsilon(0.01, 1.0, 1000, 1e-5)
    eps_s2, _ = compute_exact_subsampled_rdp_epsilon(0.01, 2.0, 1000, 1e-5)
    assert eps_s2 < eps_s1
    assert compute_naive_strong_composition_epsilon(0.01, 2.0, 1000, 1e-5) > eps_s2

    # Gate 5: Verify claim.json schema
    claim_path = LAB_DIR / "claim.json"
    assert claim_path.exists(), "Missing claim.json"
    claim = json.loads(claim_path.read_text(encoding="utf-8"))
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "zero-overhead-dp-sgd-ghost-clip"
    assert len(claim["claims"]) >= 5

    print("PASS: zero-overhead-dp-sgd-ghost-clip")
    print(f"  Lean 4.36.0 theorems verified : {n_theorems} (sorry={n_sorry})")
    print(f"  Algo 1 max FP64 grad err      : {res['algo1_grad_max_abs_err']:.3e} (norm err: {res['algo1_norm_max_abs_err']:.3e})")
    print(f"  Algo 2 max FP64 grad err      : direct={res['algo2_direct_grad_max_abs_err']:.3e}, ghost={res['algo2_ghost_grad_max_abs_err']:.3e}")
    print(f"  7B Stack T=128 HBM (F1 vs A1) : {res['mem_short_t128_f1_stack_gb']:.1f} GB -> {res['mem_short_t128_algo1_gb']*1024:.2f} MB ({res['mem_short_t128_algo1_vs_f1_stack_x']:.0f}x stack, {res['mem_short_t128_algo1_vs_f1_layer_x']:.0f}x layer)")
    print(f"  7B Stack T=2048 HBM (F2 vs A2): {res['mem_long_t2048_f2_unbounded_ghost_gb']:.2f} GB -> {res['mem_long_t2048_algo2_gb']*1024:.2f} MB ({res['mem_long_t2048_algo2_vs_f2_x']:.0f}x reduction)")
    print(f"  F3 (K=16) noise var blowup    : {res['f3_k16_empirical_var_ratio']:.2f}x (theory 16.00x)")
    print(f"  Exact RDP vs F4 (eps=3,1e-5)  : sigma={res['sigma_req_eps3_rdp']:.4f} vs {res['sigma_req_eps3_f4']:.4f} ({res['sigma_var_saving_vs_f4_x']:.2f}x noise var saving)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
