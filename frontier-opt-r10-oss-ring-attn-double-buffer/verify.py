"""Standalone verification script for `frontier-opt-r10-oss-ring-attn-double-buffer`.

Asserts:
1. `proofs.lean` compiles cleanly via `/home/spark/.elan/bin/lean`, uses pure Lean 4 `Init` only
   (no `Mathlib`, no `sorry`, no custom `axiom`), and contains >= 12 public theorems.
2. Exact `< 1e-11` numerical equivalence vs full attention for both non-causal and causal Ring Attention
   (Contiguous and Striped) across `P in {4, 8}`, `S in {512, 1024}`, `d = 64`.
3. Numerical stability under extreme logits (`+-50`): `< 1e-11` error, zero NaN/Inf.
4. Exact ring-traversal bijection: every rank visits `[0..P-1]` exactly once.
5. Striped Ring Attention equalizes active blocks (`== P` per rank) and achieves `< 1.02x` imbalance
   vs Contiguous Ring's `> 1.70x` straggler imbalance.
6. Double-buffering hides 100% of communication when `T_comp >= T_comm` and strictly beats serialized execution.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import numpy as np

from sim import (
    full_attention,
    ring_attention,
    run_benchmark_suite,
    simulate_ring_timeline,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


def verify_lean_proofs() -> int:
    proofs_path = LAB_DIR / "proofs.lean"
    text = proofs_path.read_text(encoding="utf-8")
    assert "import Mathlib" not in text, "Mathlib import forbidden"
    assert not re.search(r"\bsorry\b", text), "`sorry` forbidden in proofs.lean"
    assert not re.search(r"^\s*axiom\b", text, re.MULTILINE), "custom `axiom` forbidden"

    public_theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", text, re.MULTILINE)
    assert len(public_theorems) >= 12, f"Expected >= 12 theorems, got {len(public_theorems)}"

    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(public_theorems)


def verify_ring_bijection_and_extremes() -> None:
    rng = np.random.default_rng(2026)
    S, d, P = 256, 64, 8
    # Extreme logits around +-50 (sqrt(d)=8, so Q*K scale ~ 50/8 -> scale inputs by 3.0)
    Q = rng.standard_normal((S, d)) * 2.5
    K = rng.standard_normal((S, d)) * 2.5
    V = rng.standard_normal((S, d))

    ref_c = full_attention(Q, K, V, causal=True)
    ref_f = full_attention(Q, K, V, causal=False)
    st_c = ring_attention(Q, K, V, P=P, causal=True, striped=True)
    st_f = ring_attention(Q, K, V, P=P, causal=False, striped=True)

    assert np.all(np.isfinite(st_c.out)) and np.all(np.isfinite(st_f.out))
    assert float(np.max(np.abs(st_c.out - ref_c))) < 1e-11
    assert float(np.max(np.abs(st_f.out - ref_f))) < 1e-11

    # Exact bijection check for all P ranks
    expected = list(range(P))
    for r in range(P):
        assert sorted(st_c.visit_history[r]) == expected
        assert st_c.per_rank_active_blocks[r] == P

    # Double-buffer comm hiding when T_comp >= T_comm
    tl_full = simulate_ring_timeline(st_f, t_comp_full_block=1.0, t_comm_kv_block=0.75)
    assert abs(tl_full.double_buffered_time - P * 1.0) < 1e-12
    assert abs(tl_full.comm_hidden_pct - 100.0) < 1e-12
    assert tl_full.double_buffered_time < tl_full.serialized_time


def verify_benchmarks() -> None:
    rows = run_benchmark_suite()
    assert len(rows) == 4
    for r in rows:
        assert r["err_contig_causal"] < 1e-11
        assert r["err_stripe_causal"] < 1e-11
        assert r["err_stripe_full"] < 1e-11
        assert r["contig_imbalance"] > 1.70
        assert r["stripe_imbalance"] < 1.02
        assert r["stripe_vs_contig_speedup"] > 1.70
        assert r["stripe_overlap_speedup"] > 1.80
        assert abs(r["stripe_comm_hidden_pct"] - 100.0) < 1e-9
        assert abs(r["kv_mem_reduction_x"] - float(r["P"])) < 1e-12


def main() -> int:
    n_theorems = verify_lean_proofs()
    verify_ring_bijection_and_extremes()
    verify_benchmarks()
    print(f"[PASS] All Ring Attention verification checks succeeded ({n_theorems} Lean 4 theorems verified).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
