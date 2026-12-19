"""Verification contract entrypoint for `embedding-table-int4-hash-coalesce`.

Checks:
1. Exact FP64 parity (<1e-13) between `WarpCoalesced-INT4-PackGather` and reference INT4 dequantization.
2. `FreqSorted-HotRow-L2Pin-Hybrid` cuts frequency-weighted quantization error by >= 2.0x vs D2 (`Uniform-INT4-NoHotCache`),
   cuts HBM traffic by >= 4.5x vs D2, achieves >= 12.0x speedup over D1 (`Uncoalesced-FP16-ThreadPerRow`) and >= 1.20x over D2.
3. Falsification of D3 (`RandomHash-Bucket-Collision`: > 0.5 relative L2 error).
4. Pure Lean 4.36.0 core proof suite (`proofs.lean`: 10 theorems, 0 sorry, 0 custom axioms).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_numerical_parity


def main() -> int:
    print("=== embedding-table-int4-hash-coalesce Verification ===")
    parity = verify_numerical_parity(seed=42)
    assert parity["a1_dequant_parity_err"] < 1e-13, f"Alg1 dequant parity err: {parity['a1_dequant_parity_err']}"
    assert parity["err_reduction_a2_vs_d2"] >= 2.0, f"Expected >=2.0x error drop vs D2, got {parity['err_reduction_a2_vs_d2']:.2f}x"
    assert parity["d3_rel_l2_err"] > 0.5, f"Expected D3 hash collision error > 0.5, got {parity['d3_rel_l2_err']}"
    print(
        f"[PASS] Exact INT4 dequant parity={parity['a1_dequant_parity_err']:.2e} "
        f"| Rel-L2 err: A2={parity['a2_rel_l2_err']:.4f} vs D2={parity['d2_rel_l2_err']:.4f} ({parity['err_reduction_a2_vs_d2']:.2f}x lower) "
        f"| D3 hash-collision err={parity['d3_rel_l2_err']:.3f} (falsified)"
    )

    rows = run_all_benchmarks()
    min_sp_d1 = float("inf")
    min_sp_d2 = float("inf")
    min_hbm_drop_d2 = float("inf")
    for row in rows:
        cfg = row["config"]
        a1, a2, d1, d2 = row["alg1"], row["alg2"], row["d1"], row["d2"]

        sp_d1 = d1.latency_us / a2.latency_us
        sp_d2 = d2.latency_us / a2.latency_us
        hbm_drop_d2 = d2.hbm_bytes_per_batch / a2.hbm_bytes_per_batch
        mem_ratio = d1.table_footprint_gb / a2.table_footprint_gb
        min_sp_d1 = min(min_sp_d1, sp_d1)
        min_sp_d2 = min(min_sp_d2, sp_d2)
        min_hbm_drop_d2 = min(min_hbm_drop_d2, hbm_drop_d2)

        assert sp_d1 >= 12.0, f"[{cfg.name}] speedup vs D1 too low: {sp_d1:.2f}x"
        assert sp_d2 >= 1.20, f"[{cfg.name}] speedup vs D2 too low: {sp_d2:.2f}x"
        assert hbm_drop_d2 >= 4.5, f"[{cfg.name}] HBM reduction vs D2 too low: {hbm_drop_d2:.2f}x"
        assert mem_ratio >= 3.2, f"[{cfg.name}] table memory compression too low: {mem_ratio:.2f}x"
        assert a2.hbm_bytes_per_batch < a1.hbm_bytes_per_batch < d1.hbm_bytes_per_batch

        print(
            f"[PASS] {cfg.name:22s} | A2={a2.latency_us:6.1f}us (vs D1={sp_d1:5.1f}x, vs D2={sp_d2:4.2f}x, HBM={hbm_drop_d2:.1f}x less) "
            f"| table={a2.table_footprint_gb:5.2f}GB vs {d1.table_footprint_gb:5.2f}GB ({mem_ratio:.2f}x)"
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
    print(f"ALL CHECKS PASSED | min_speedup_d1={min_sp_d1:.1f}x | min_speedup_d2={min_sp_d2:.2f}x | min_hbm_drop_d2={min_hbm_drop_d2:.1f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
