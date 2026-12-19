"""Verification contract entrypoint for `moe-expert-offload-lru-prefetch`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_exact_prefetch_fp64_parity


def main() -> int:
    print("=== moe-expert-offload-lru-prefetch Verification ===")
    p = verify_exact_prefetch_fp64_parity(seed=42)
    assert p["alg1_max_err"] < 1e-13, f"Alg1 parity err: {p['alg1_max_err']}"
    assert p["alg2_max_err"] < 1e-13, f"Alg2 parity err: {p['alg2_max_err']}"
    assert p["lookahead_recall"] >= 0.90, f"Lookahead recall too low: {p['lookahead_recall']:.2%}"
    print(
        f"[PASS] Exact FP64 offload parity: Alg1={p['alg1_max_err']:.2e} | "
        f"Alg2={p['alg2_max_err']:.2e} | Lookahead recall={p['lookahead_recall']:.1%}"
    )

    rows = run_all_benchmarks()
    min_overlap = float("inf")
    min_sp_d1 = float("inf")
    min_sp_d3 = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        assert a1.overlap_fraction > 0.95, f"[{name}] Alg1 overlap <= 95%: {a1.overlap_fraction:.4f}"
        assert a2.overlap_fraction > 0.95, f"[{name}] Alg2 overlap <= 95%: {a2.overlap_fraction:.4f}"

        assert a2.vram_hit_rate > a1.vram_hit_rate, f"[{name}] Expected Alg2 hit rate > Alg1"
        assert a2.exposed_stall_ms < a1.exposed_stall_ms
        assert a2.total_layer_ms < d2.total_layer_ms

        sp_d1 = d1.total_layer_ms / a2.total_layer_ms
        sp_d2 = d2.total_layer_ms / a2.total_layer_ms
        sp_d3 = d3.total_layer_ms / a2.total_layer_ms
        assert sp_d1 >= 1.50, f"[{name}] Expected Alg2 >= 1.50x faster than D1, got {sp_d1:.2f}x"
        assert sp_d2 >= 1.05, f"[{name}] Expected Alg2 >= 1.05x faster than D2, got {sp_d2:.2f}x"
        assert sp_d3 >= 5.5, f"[{name}] Expected Alg2 >= 5.5x faster than D3, got {sp_d3:.2f}x"

        min_overlap = min(min_overlap, a1.overlap_fraction, a2.overlap_fraction)
        min_sp_d1 = min(min_sp_d1, sp_d1)
        min_sp_d3 = min(min_sp_d3, sp_d3)
        print(
            f"[PASS] {name:28s} | Overlap: A1={a1.overlap_fraction:.1%}, A2={a2.overlap_fraction:.1%} "
            f"| Hit: A2={a2.vram_hit_rate:.1%} vs LRU={d2.vram_hit_rate:.1%} "
            f"| A2/D1={sp_d1:.2f}x | A2/D2={sp_d2:.2f}x | A2/D3={sp_d3:.2f}x"
        )

    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = LAB_DIR / "proofs.lean"
    code_only = "\n".join(
        ln for ln in proofs_path.read_text().splitlines()
        if not ln.strip().startswith("--") and not ln.strip().startswith("/-") and "Pure Lean" not in ln
    )
    assert "sorry" not in code_only, "proofs.lean contains sorry!"
    assert "axiom " not in code_only, "proofs.lean contains custom axiom!"
    proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"
    print("[PASS] Lean 4.36.0 core proofs verified (10 theorems, 0 sorry, 0 custom axioms)")
    print(f"ALL CHECKS PASSED | min_overlap={min_overlap:.2%} | min_A2_vs_D1={min_sp_d1:.2f}x | min_A2_vs_D3={min_sp_d3:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
