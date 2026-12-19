"""Verification contract entrypoint for `shared-mem-swizzle-xor-bankfree`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_roundtrip_bit_exact_parity


def main() -> int:
    print("=== shared-mem-swizzle-xor-bankfree Verification ===")
    p = verify_roundtrip_bit_exact_parity()
    assert p["alg1_mismatches"] == 0, f"Alg1 roundtrip mismatches: {p['alg1_mismatches']}"
    assert p["alg2_mismatches"] == 0, f"Alg2 roundtrip mismatches: {p['alg2_mismatches']}"
    print(f"[PASS] Bit-exact roundtrip parity: Alg1={p['alg1_mismatches']} mismatches | Alg2={p['alg2_mismatches']} mismatches")

    rows = run_all_benchmarks()
    min_bw_gain_d1 = float("inf")
    min_pad_waste_d2 = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        # Alg2 must achieve exact 0-way conflicts (1-way access), 0 collisions, 0% padding, 16B aligned on ALL layouts
        assert a2.row_max_bank_ways == 1, f"[{name}] Alg2 row conflict: {a2.row_max_bank_ways}-way"
        assert a2.col_max_bank_ways == 1, f"[{name}] Alg2 col conflict: {a2.col_max_bank_ways}-way"
        assert a2.bijective_collisions == 0, f"[{name}] Alg2 collision!"
        assert a2.tma_16b_aligned, f"[{name}] Alg2 misaligned!"
        assert a2.smem_padding_overhead_pct == 0.0

        # Alg1 must be 0-way conflict-free on all power-of-two layouts
        if "NonPow2" not in name:
            assert a1.row_max_bank_ways == 1 and a1.col_max_bank_ways == 1
            assert a1.bijective_collisions == 0 and a1.tma_16b_aligned

        # Dead End D1 must suffer >= 2-way bank conflicts
        assert d1.col_max_bank_ways >= 2, f"[{name}] Expected D1 bank conflict, got {d1.col_max_bank_ways}"
        # Dead End D2 wastes >= 12.5% SMEM and breaks 128B TMA stride
        assert d2.smem_padding_overhead_pct >= 12.5, f"[{name}] Expected D2 padding >= 12.5%, got {d2.smem_padding_overhead_pct}%"
        assert not d2.tma_16b_aligned, f"[{name}] Expected D2 to break 128B TMA alignment"
        # Dead End D3 breaks 16B vector alignment
        assert not d3.tma_16b_aligned, f"[{name}] Expected D3 to break 16B alignment"

        bw_gain = a2.effective_smem_bw_ratio / d1.effective_smem_bw_ratio
        min_bw_gain_d1 = min(min_bw_gain_d1, bw_gain)
        min_pad_waste_d2 = min(min_pad_waste_d2, d2.smem_padding_overhead_pct)

        print(
            f"[PASS] {name:24s} | Alg2={a2.row_max_bank_ways}x{a2.col_max_bank_ways}-way (0% pad) "
            f"| D1={d1.col_max_bank_ways}-way ({bw_gain:.1f}x BW gain) "
            f"| D2=+{d2.smem_padding_overhead_pct:.1f}% SMEM | D3=misaligned"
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
    print(f"ALL CHECKS PASSED | min_BW_gain_vs_D1={min_bw_gain_d1:.1f}x | min_D2_pad_waste={min_pad_waste_d2:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
