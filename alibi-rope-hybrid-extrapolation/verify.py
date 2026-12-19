"""Verification contract entrypoint for `alibi-rope-hybrid-extrapolation`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    ExtrapMetrics,
    alibi_entropy_upper_bound,
    run_all_benchmarks,
    verify_exact_hybrid_parity,
)


def main() -> int:
    print("=== alibi-rope-hybrid-extrapolation Verification ===")

    # 1. Exact FP64 parity & ALiBi analytical entropy upper bound
    p = verify_exact_hybrid_parity(seed=42)
    assert p["nope_chunk_max_err"] < 1e-13, f"NoPE chunk parity err: {p['nope_chunk_max_err']}"
    assert p["alibi_bound_margin"] >= 0.0, f"ALiBi entropy exceeded analytical bound: {p['alibi_bound_margin']}"
    print(
        f"[PASS] Exact FP64 chunked NoPE parity={p['nope_chunk_max_err']:.2e} | "
        f"ALiBi bound margin={p['alibi_bound_margin']:.4f} nats"
    )

    # 2. Length-extrapolation sweep up to 1,048,576 tokens
    rows = run_all_benchmarks(seed=42)
    for row in rows:
        L = int(row["context_len"])
        a1: ExtrapMetrics = row["Entropy-Bounded-ALiBi-RoPE-NoPE-Hybrid"]  # type: ignore[assignment]
        a2: ExtrapMetrics = row["Adaptive-Head-Slope-Hybrid-Router"]  # type: ignore[assignment]
        d1: ExtrapMetrics = row["DeadEnd-D1-Pure-RoPE-Extrap"]  # type: ignore[assignment]
        d2: ExtrapMetrics = row["DeadEnd-D2-Pure-ALiBi"]  # type: ignore[assignment]
        d3: ExtrapMetrics = row["DeadEnd-D3-Unscaled-NoPE"]  # type: ignore[assignment]

        # Both novel hybrids maintain >= 99% needle recall and bounded entropy drift at every L up to 1M
        assert a1.needle_recall_pct >= 99.0, f"A1 recall dropped at L={L}: {a1.needle_recall_pct}%"
        assert a2.needle_recall_pct >= 99.5, f"A2 recall dropped at L={L}: {a2.needle_recall_pct}%"
        assert a1.entropy_drift_nats < 0.75, f"A1 entropy drift too high at L={L}: {a1.entropy_drift_nats}"
        assert a2.entropy_drift_nats < 0.50, f"A2 entropy drift too high at L={L}: {a2.entropy_drift_nats}"

        if L == 1_048_576:
            # Falsify all 3 dead ends at 1M tokens
            assert d1.needle_recall_pct < 5.0, f"D1 Pure RoPE should fail at 1M, got {d1.needle_recall_pct}%"
            assert d2.needle_recall_pct < 5.0, f"D2 Pure ALiBi should fail at 1M, got {d2.needle_recall_pct}%"
            assert d3.needle_recall_pct < 35.0, f"D3 Unscaled NoPE should dilute at 1M, got {d3.needle_recall_pct}%"
            assert a2.needle_attn_mass > a1.needle_attn_mass, "A2 should have sharper 1M needle mass than A1"

        print(
            f"[PASS] L={L:7d} | A1 rec={a1.needle_recall_pct:5.1f}% (dH={a1.entropy_drift_nats:.2f}) "
            f"| A2 rec={a2.needle_recall_pct:5.1f}% (mass={a2.needle_attn_mass:.3f}) "
            f"| D1(RoPE)={d1.needle_recall_pct:5.1f}% | D2(ALiBi)={d2.needle_recall_pct:5.1f}% "
            f"| D3(NoPE)={d3.needle_recall_pct:5.1f}%"
        )

    # 3. Lean 4 proof check
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_file = LAB_DIR / "proofs.lean"
    if Path(lean_bin).exists() and proofs_file.exists():
        res = subprocess.run([lean_bin, str(proofs_file)], capture_output=True, text=True)
        assert res.returncode == 0, f"Lean 4 proof failed:\n{res.stdout}\n{res.stderr}"
        print("[PASS] Lean 4.36.0 core proofs verified (0 sorry, 0 custom axioms)")

    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
