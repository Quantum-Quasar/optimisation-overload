"""Standalone verification script for Flash-Decoding Split-KV Parallel Sequence Reduction
with Associative Log-Sum-Exp (LSE) (`frontier-opt-r10-oss-flash-decoding-splitkv-lse`).

Checks:
1. Pure Lean 4 (`Init` only) compilation & static audit (>=12 theorems, 0 Mathlib/sorry/axiom).
2. Exact FP64 output & LSE equivalence (`<1e-12`) across divisible and non-divisible `(S, K)`
   pairs (including prime `S = 517`) and uneven arbitrary `split_sizes`.
3. Numerical stability under extreme logits (`+-80` in FP32) vs `NaN` overflow in naive
   un-stabilized `exp(LSE_k)` reduction.
4. H100-SXM5 Batch=1 GQA (`H_kv = 8, 132 SMs`) occupancy jump from `<10%` (`6.1%`) to
   `>90%` (`97.0%` at `K=16`, `100.0%` at `K=17`) and decode latency speedup `>8x` (`14.76x` at `S=65536`).
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

import numpy as np

from sim import (
    flash_decoding_splitkv,
    flash_decoding_unstable_lse,
    monolithic_decode_attention,
    run_roofline_sweep,
    verify_exact_equivalence_matrix,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")
PROOFS_PATH = LAB_DIR / "proofs.lean"


def verify_lean_proofs() -> int:
    text = PROOFS_PATH.read_text(encoding="utf-8")
    assert "import Mathlib" not in text, "Forbidden Mathlib import found in proofs.lean"
    assert not re.search(r"\bsorry\b", text), "Forbidden `sorry` found in proofs.lean"
    assert not re.search(r"^\s*axiom\b", text, re.MULTILINE), (
        "Forbidden custom `axiom` found in proofs.lean"
    )
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_]+)", text, re.MULTILINE)
    assert len(theorems) >= 12, f"Expected >= 12 theorems, found {len(theorems)}"

    proc = subprocess.run(
        [str(LEAN_BIN), str(PROOFS_PATH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def main() -> int:
    t0 = time.perf_counter()

    # 1. Lean 4 proofs
    n_theorems = verify_lean_proofs()
    print(f"[PASS] Lean 4 proofs compiled cleanly ({n_theorems} pure Init theorems, 0 sorry/axiom/Mathlib)")

    # 2. Exact FP64 equivalence across divisible & non-divisible (S, K) pairs
    eq = verify_exact_equivalence_matrix(seed=42)
    max_o = max(v[0] for v in eq.values())
    max_l = max(v[1] for v in eq.values())
    assert max_o < 1e-12, f"Output parity error {max_o} >= 1e-12"
    assert max_l < 1e-12, f"LSE parity error {max_l} >= 1e-12"
    print(f"[PASS] Exact FP64 Split-KV equivalence ({len(eq)} pairs, incl. prime S=517): max_out_err={max_o:.2e}, max_lse_err={max_l:.2e}")

    # 3. Extreme logits (+-80) stability in FP32 vs unstable LSE overflow
    rng = np.random.default_rng(7)
    # Construct FP32 inputs producing dot-product logits in [-80, +95] (exceeds exp(88.7) FP32 overflow)
    q32 = (rng.standard_normal((8, 32)) * 2.5).astype(np.float32)
    k32 = (rng.standard_normal((2, 256, 32)) * 2.5).astype(np.float32)
    # Inject strong aligned key so max logit reaches ~+95 (guaranteed FP32 exp overflow if unshifted)
    k32[:, 42, :] = (q32.reshape(2, 4, 32)[:, 0, :] * 12.0).astype(np.float32)
    v32 = rng.standard_normal((2, 256, 32)).astype(np.float32)

    o_stable, lse_stable = flash_decoding_splitkv(q32, k32, v32, num_splits=8, scale=1.0)
    o_ref64, _ = monolithic_decode_attention(q32.astype(np.float64), k32.astype(np.float64), v32.astype(np.float64), scale=1.0)
    _, unstable_nans = flash_decoding_unstable_lse(q32, k32, v32, num_splits=8, scale=1.0)

    assert np.all(np.isfinite(o_stable)) and np.all(np.isfinite(lse_stable))
    err_extreme = float(np.max(np.abs(o_stable.astype(np.float64) - o_ref64)))
    assert err_extreme < 1e-5, f"Extreme logit FP32 error too large: {err_extreme}"
    assert unstable_nans > 0, "Expected unstable LSE to overflow to NaN under extreme logits"
    print(
        f"[PASS] Extreme logit stability (FP32): stable err={err_extreme:.2e} (0 NaN) vs "
        f"unstable LSE NaN/Inf count={unstable_nans}"
    )

    # 4. H100 SM occupancy & latency speedup sweep
    sweep = run_roofline_sweep(seq_lengths=(4096, 16384, 65536), split_counts=(1, 4, 8, 16, 17, 32))
    r65k = {r.num_splits: r for r in sweep[65536]}
    r16k = {r.num_splits: r for r in sweep[16384]}
    assert r65k[1].sm_utilization_pct < 10.0, f"Expected <10% monolithic SM util, got {r65k[1].sm_utilization_pct}"
    assert r65k[16].sm_utilization_pct > 90.0, f"Expected >90% Split-KV SM util, got {r65k[16].sm_utilization_pct}"
    assert r65k[17].sm_utilization_pct == 100.0
    assert r16k[16].speedup_vs_k1 > 8.0
    assert r65k[16].speedup_vs_k1 > 12.0
    print(
        f"[PASS] H100 Batch=1 GQA Roofline: SM util {r65k[1].sm_utilization_pct:.1f}% (K=1) -> "
        f"{r65k[16].sm_utilization_pct:.1f}% (K=16) / {r65k[17].sm_utilization_pct:.1f}% (K=17); "
        f"speedup={r16k[16].speedup_vs_k1:.2f}x (S=16K), {r65k[16].speedup_vs_k1:.2f}x (S=64K)"
    )

    elapsed = time.perf_counter() - t0
    print(f"ALL CHECKS PASSED in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
