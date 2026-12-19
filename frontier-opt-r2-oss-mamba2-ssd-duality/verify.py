"""Full verification suite for Mamba-2 State Space Duality (SSD) Chunkwise
Semiseparable Matrix Decomposition (`frontier-opt-r2-oss-mamba2-ssd-duality`).

Checks:
1. Pure Lean 4 (`Init` only) compilation & static audit (>=8 theorems, 0 Mathlib/sorry/axiom).
2. Exact FP64 numerical equivalence (<1e-12) across sequential O(T), naive O(T^2), and
   4-step Chunkwise SSD across T in {256, 512, 1024, 2048} (outputs + final hidden states).
3. Arithmetic intensity (>40x vs sequential) and FLOP reduction (16x vs quadratic at T=2048)
   plus real CPU wall-clock speedups.
4. Chunk-size sweep confirming optimal block size Q*=64 dominates small/large extremes.
5. `segsum_unstable` FP32 catastrophic cancellation graveyard (>100x worse than `segsum_stable`).
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

from sim import (
    compute_arithmetic_intensity,
    run_chunk_size_sweep,
    run_parity_and_benchmark,
    ssd_chunkwise,
    ssd_sequential_recurrence,
    test_segsum_instability_graveyard,
)
import numpy as np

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
    assert len(theorems) >= 8, f"Expected >= 8 theorems, found {len(theorems)}"

    proc = subprocess.run(
        [str(LEAN_BIN), str(PROOFS_PATH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def main() -> int:
    t_start = time.perf_counter()

    # 1. Lean 4 proofs
    n_theorems = verify_lean_proofs()
    print(f"[PASS] Lean 4 proofs compiled cleanly ({n_theorems} pure Init theorems, 0 sorry/axiom/Mathlib)")

    # 2. Exact FP64 parity + wall-clock & roofline benchmarks
    results = run_parity_and_benchmark(
        seq_lengths=(256, 512, 1024, 2048),
        chunk_size=64,
        n_dim=64,
        p_dim=64,
        seed=42,
    )
    max_err_all = 0.0
    for t_len, r in results.items():
        assert r.max_err_ssd_vs_seq < 1e-12, f"T={t_len}: SSD vs Seq error {r.max_err_ssd_vs_seq}"
        assert r.max_err_ssd_vs_quad < 1e-12, f"T={t_len}: SSD vs Quad error {r.max_err_ssd_vs_quad}"
        assert r.max_err_state_vs_seq < 1e-12, f"T={t_len}: State error {r.max_err_state_vs_seq}"
        max_err_all = max(
            max_err_all, r.max_err_ssd_vs_seq, r.max_err_ssd_vs_quad, r.max_err_state_vs_seq
        )
        assert r.ai_gain_vs_seq > 40.0, f"T={t_len}: AI gain too low ({r.ai_gain_vs_seq:.2f}x)"
        print(
            f"  T={t_len:4d} | max_err={max(r.max_err_ssd_vs_seq, r.max_err_ssd_vs_quad):.2e} | "
            f"seq={r.seq_ms:6.2f}ms quad={r.quad_ms:6.2f}ms ssd={r.ssd_ms:5.2f}ms | "
            f"speedup={r.cpu_speedup_vs_seq:4.1f}x(seq) {r.cpu_speedup_vs_quad:5.1f}x(quad) | "
            f"AI={r.ssd_ai:.1f} FLOP/B ({r.ai_gain_vs_seq:.1f}x) | FLOP_red={r.flop_reduction_vs_quad:.1f}x"
        )

    r2048 = results[2048]
    assert r2048.cpu_speedup_vs_seq > 2.0, f"Expected >2x vs seq at T=2048, got {r2048.cpu_speedup_vs_seq:.2f}x"
    assert r2048.cpu_speedup_vs_quad > 15.0, f"Expected >15x vs quad at T=2048, got {r2048.cpu_speedup_vs_quad:.2f}x"
    assert abs(r2048.flop_reduction_vs_quad - 16.0) < 1e-9
    print(f"[PASS] Exact FP64 parity across all T (max error = {max_err_all:.2e} < 1e-12)")

    # 3. Chunk-size sweep (excluding slow Q=1 from multi-rep sweep; check Q=1 separately at T=128)
    sweep = run_chunk_size_sweep(
        t_len=1024,
        chunk_sizes=(8, 16, 32, 64, 128, 256, 512),
        n_dim=64,
        p_dim=64,
        seed=42,
    )
    for q, (ms, ai, err) in sweep.items():
        assert err < 1e-12, f"Q={q}: parity error {err}"
    assert sweep[64][0] < sweep[8][0], "Q=64 must beat small-chunk Q=8"
    assert sweep[64][0] < sweep[512][0], "Q=64 must beat oversized-chunk Q=512"
    # Degenerate Q=1 collapse check at T=128
    rng = np.random.default_rng(7)
    x1 = rng.standard_normal((128, 64))
    la1 = -rng.uniform(0.01, 0.35, size=(128,))
    b1 = rng.standard_normal((128, 64)) / 8.0
    c1 = rng.standard_normal((128, 64)) / 8.0
    y_s1, _ = ssd_sequential_recurrence(x1, la1, b1, c1)
    y_q1, _ = ssd_chunkwise(x1, la1, b1, c1, chunk_size=1)
    assert float(np.max(np.abs(y_q1 - y_s1))) < 1e-12
    q1_ai = compute_arithmetic_intensity(1024, 64, 64, 1)["chunkwise_ssd"][2]
    assert q1_ai < 1.1, f"Q=1 should collapse to ~1.0 FLOP/B, got {q1_ai:.2f}"
    print(
        f"[PASS] Chunk-size sweep verified: Q=64 ({sweep[64][0]:.2f}ms) beats "
        f"Q=8 ({sweep[8][0]:.2f}ms) and Q=512 ({sweep[512][0]:.2f}ms); Q=1 AI={q1_ai:.2f} FLOP/B"
    )

    # 4. Segsum numerical instability graveyard check
    err_stable, err_unstable, nan_inf = test_segsum_instability_graveyard(t_len=512, seed=42)
    ratio = err_unstable / max(err_stable, 1e-15)
    assert ratio > 100.0, f"Expected >100x instability ratio, got {ratio:.1f}x"
    print(
        f"[PASS] Segsum instability graveyard verified: stable={err_stable:.2e} vs "
        f"unstable={err_unstable:.2e} ({ratio:.0f}x worse, nan_inf={nan_inf})"
    )

    elapsed = time.perf_counter() - t_start
    print(f"ALL CHECKS PASSED in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
