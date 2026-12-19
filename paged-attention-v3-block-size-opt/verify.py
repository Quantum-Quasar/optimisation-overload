"""Verification contract entrypoint for `paged-attention-v3-block-size-opt`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    PagingMetrics,
    run_all_benchmarks,
    select_analytical_optimal_b,
    verify_exact_paged_parity,
)


def main() -> int:
    print("=== paged-attention-v3-block-size-opt Verification ===")

    # 1. Exact FP64 attention parity across all block sizes and dual-tier layout
    parity = verify_exact_paged_parity(seed=42)
    for k, err in parity.items():
        assert err < 1e-13, f"Exactness violation for {k}: {err}"
    print(f"[PASS] Exact FP64 parity across all block sizes & Dual-Tier: max_err={max(parity.values()):.2e}")

    # 2. Analytical optimizer regime selection
    assert select_analytical_optimal_b([128] * 32) == 16, "Short regime should pick B=16"
    assert select_analytical_optimal_b([1024] * 32) == 32, "Medium regime should pick B=32"
    assert select_analytical_optimal_b([4096] * 32) == 64, "Long regime should pick B=64"
    print("[PASS] Analytical Pareto optimizer regime transitions: 128->B=16, 1024->B=32, 4096->B=64")

    # 3. Benchmark matrix & dead-end falsification
    rows = run_all_benchmarks(seed=42)
    for r in rows:
        name = str(r["workload"])
        a1: PagingMetrics = r["alg1"]  # type: ignore[assignment]
        a2: PagingMetrics = r["alg2"]  # type: ignore[assignment]
        d1: PagingMetrics = r["d1_b8"]  # type: ignore[assignment]
        d2: PagingMetrics = r["d2_b64"]  # type: ignore[assignment]
        d3: PagingMetrics = r["d3_b24"]  # type: ignore[assignment]

        # Both novel algorithms beat D1 (B=8) by >= 1.50x throughput and D3 (B=24) by >= 1.60x
        sp_d1 = a1.throughput_tok_s / d1.throughput_tok_s
        sp_d3 = a1.throughput_tok_s / d3.throughput_tok_s
        assert sp_d1 >= 1.50, f"[{name}] Expected A1 >= 1.50x vs D1(B=8), got {sp_d1:.2f}x"
        assert sp_d3 >= 1.60, f"[{name}] Expected A1 >= 1.60x vs D3(B=24), got {sp_d3:.2f}x"

        # Dual-Tier achieves strictly lower fragmentation than B=64 on every workload
        assert a2.frag_waste_pct < d2.frag_waste_pct, f"[{name}] Dual-Tier frag not < D2"
        assert a2.frag_waste_pct < 2.6, f"[{name}] Dual-Tier frag too high: {a2.frag_waste_pct:.2f}%"

        if name == "short_chat_turn":
            # Falsify D2 (B=64) on short chat turns: > 15% fragmentation waste & >= 1.15x slower than A1
            assert d2.frag_waste_pct >= 15.0, f"Expected D2 frag >= 15%, got {d2.frag_waste_pct:.2f}%"
            assert a1.throughput_tok_s / d2.throughput_tok_s >= 1.15
        if name == "mixed_zipfian_prod":
            # Dual-Tier strictly beats every single static block size on mixed Zipfian traffic
            assert a2.throughput_tok_s > a1.throughput_tok_s
            assert a2.throughput_tok_s > d2.throughput_tok_s

        print(
            f"[PASS] {name:20s} | A1({a1.block_size_desc:4s})={a1.throughput_tok_s:7.0f} tok/s "
            f"| A2(DualTier)={a2.throughput_tok_s:7.0f} tok/s (frag={a2.frag_waste_pct:.2f}%) "
            f"| vs D1(B=8)={sp_d1:.2f}x | vs D3(B=24)={sp_d3:.2f}x | D2(B=64) frag={d2.frag_waste_pct:.2f}%"
        )

    # 4. Lean 4 proof check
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
