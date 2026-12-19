"""Standalone verification script for FlashMLA Matrix Absorption (`frontier-opt-r2-oss-flashmla-absorb-gemm`).

Asserts:
1. Lean 4 proofs (`proofs.lean`): pure Init (0 Mathlib, 0 sorry, 0 custom axioms), >=8 theorems, exit 0.
2. Exact FP64 numerical parity (<1e-12) between Standard Decompressed MLA and Absorbed MLA (NoPE & +RoPE).
3. Exact KV HBM compression ratio (>93% reduction; 98.24% / 56.9x at DeepSeek-V3 H=128).
4. Decode FLOP crossover S*, >100x decode FLOP savings at S >= 4096, and Prefill 3.18x inversion.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

from sim import (
    MLAConfig,
    compute_exact_flop_crossover_seq_len,
    evaluate_mla_performance,
    run_benchmark_suite,
)

LAB_DIR = Path(__file__).resolve().parent
LEAN_BIN = Path(os.environ.get("LEAN_BIN", "/home/spark/.elan/bin/lean"))


def check_lean_proofs() -> int:
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    text = proofs_path.read_text(encoding="utf-8")
    code_only = "\n".join(line.split("--", 1)[0] for line in text.splitlines())

    assert not re.search(r"\bimport\s+Mathlib\b", code_only), "Forbidden Mathlib import found"
    assert not re.search(r"\bsorry\b", code_only), "Forbidden sorry found"
    assert not re.search(r"\baxiom\b", code_only), "Forbidden custom axiom found"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code_only, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >= 8 theorems, found {len(theorems)}"

    assert LEAN_BIN.exists(), f"Lean binary not found at {LEAN_BIN}"
    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    print(f"[PASS] Lean 4 pure-Init verification: {len(theorems)} theorems verified, 0 errors.")
    return len(theorems)


def check_parity_and_roofline() -> None:
    cfg = MLAConfig()
    parity, decode_sweep, prefill_check = run_benchmark_suite()

    # Exact FP64 numerical parity (<1e-12)
    assert parity.max_attn_score_err < 1e-12
    assert parity.max_abs_err_nope < 1e-12
    assert parity.max_abs_err_with_rope < 1e-12

    # Exact FLOP crossover S*
    s_star = compute_exact_flop_crossover_seq_len(cfg, s_q=1)
    assert 1.0 < s_star < 1.1

    # Check decode sweep invariants
    by_s = {r.seq_len: r for r in decode_sweep}
    for S, r in by_s.items():
        assert r.kv_hbm_reduction_pct > 93.0
        assert r.kv_compression_ratio > 50.0
        assert r.absorb_gflops < r.decomp_gflops
        assert r.ai_absorb_flops_per_byte > 190.0 * r.ai_mha_flops_per_byte

    assert by_s[4096].flop_speedup_vs_decomp > 110.0
    assert by_s[131072].flop_speedup_vs_decomp > 120.0
    assert by_s[131072].wall_speedup_vs_mha > 45.0
    assert by_s[131072].wall_speedup_vs_decomp > 90.0

    # Prefill graveyard check: absorbed is >3x MORE expensive at S_q = S = 4096
    assert prefill_check.absorb_gflops > 3.0 * prefill_check.decomp_gflops

    print(
        f"[PASS] FP64 parity ({parity.max_abs_err_nope:.2e} NoPE, {parity.max_abs_err_with_rope:.2e} +RoPE), "
        f"KV HBM -{by_s[131072].kv_hbm_reduction_pct:.2f}% ({by_s[131072].kv_compression_ratio:.1f}x), "
        f"128K decode {by_s[131072].flop_speedup_vs_decomp:.1f}x FLOP / {by_s[131072].wall_speedup_vs_mha:.2f}x wall speedup."
    )


def main() -> int:
    t0 = time.perf_counter()
    check_lean_proofs()
    check_parity_and_roofline()
    elapsed = time.perf_counter() - t0
    print(f"ALL CHECKS PASSED in {elapsed:.2f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
