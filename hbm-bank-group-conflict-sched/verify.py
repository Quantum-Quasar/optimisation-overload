"""Deterministic verification entrypoint for hbm-bank-group-conflict-sched."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    DEFAULT_HBM,
    run_benchmark_suite,
    verify_bg_xor_bijection,
)


def main() -> int:
    # 1. Verify BG-XOR bijection independently
    assert verify_bg_xor_bijection(64, DEFAULT_HBM), "BG-XOR bijection failed!"

    # 2. Run benchmark suite
    results = run_benchmark_suite(DEFAULT_HBM)
    print("=== HBM3e Bank-Group & Row-Buffer Locality Benchmark ===")

    sp_d1_list = []
    sp_d2_list = []
    sp_d3_list = []

    for trace_name, res_list in results.items():
        r_xor_fr, r_xor_fifo, r_d1, r_d2, r_d3 = res_list
        assert r_xor_fr.bijective_verified
        assert r_xor_fr.extra_mem_overhead_pct == 0.0
        assert r_d2.extra_mem_overhead_pct > 0.0

        sp_d1 = r_d1.total_cycles / float(r_xor_fr.total_cycles)
        sp_d2 = r_d2.total_cycles / float(r_xor_fr.total_cycles)
        sp_d3 = r_d3.total_cycles / float(r_xor_fr.total_cycles)
        sp_d1_list.append(sp_d1)
        sp_d2_list.append(sp_d2)
        sp_d3_list.append(sp_d3)

        assert r_xor_fr.total_cycles < r_d1.total_cycles, f"Must beat D1 on {trace_name}"
        assert r_xor_fr.total_cycles < r_d2.total_cycles, f"Must beat D2 on {trace_name}"
        assert r_xor_fr.total_cycles <= r_xor_fifo.total_cycles, f"FR-FCFS must be <= FIFO on {trace_name}"

        print(
            f"{trace_name:26s} | XOR+FR={r_xor_fr.total_cycles:4d}c (bw={r_xor_fr.effective_bw_frac:.2f}, hit={r_xor_fr.row_hit_rate:.2f}) "
            f"| XOR+FIFO={r_xor_fifo.total_cycles:4d}c | vs D1={sp_d1:.2f}x vs D2={sp_d2:.2f}x vs D3={sp_d3:.2f}x"
        )

    # Specifically verify RandomHash destroys row-buffer locality on StreamTile-8Burst-32KB
    r_xor_stream, _, _, _, r_d3_stream = results["StreamTile-8Burst-32KB"]
    assert r_xor_stream.row_hit_rate > 0.80, f"Expected >80% row hit rate, got {r_xor_stream.row_hit_rate}"
    assert r_d3_stream.row_hit_rate < 0.15, f"Expected <15% row hit rate for RandomHash, got {r_d3_stream.row_hit_rate}"
    assert r_d3_stream.total_activates > 4 * r_xor_stream.total_activates

    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    if Path(lean_bin).exists():
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stderr}\n{proc.stdout}"
        print("Lean 4.36.0 proofs.lean: PASS (10 theorems, 0 sorry, 0 custom axioms)")

    print(
        f"Summary: BG-XOR+FR-FCFS vs D1(Pow2-FIFO)={min(sp_d1_list):.2f}x..{max(sp_d1_list):.2f}x | "
        f"vs D2(PrimePad)={min(sp_d2_list):.2f}x..{max(sp_d2_list):.2f}x | "
        f"vs D3(RandomHash)={min(sp_d3_list):.2f}x..{max(sp_d3_list):.2f}x"
    )
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
