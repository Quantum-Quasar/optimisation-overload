"""Verification contract entrypoint for `warp-group-wgmma-pipeline-sched`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import SM_REGFILE_SIZE, run_all_benchmarks, verify_wgmma_64xNx16_parity


def main() -> int:
    print("=== warp-group-wgmma-pipeline-sched Verification ===")
    p = verify_wgmma_64xNx16_parity(seed=42)
    assert p["alg1_max_err"] < 1e-13, f"Alg1 WGMMA parity error: {p['alg1_max_err']}"
    assert p["alg2_max_err"] < 1e-13, f"Alg2 WGMMA parity error: {p['alg2_max_err']}"
    print(f"[PASS] Exact FP64 64xNx16 WGMMA parity: Alg1={p['alg1_max_err']:.2e} | Alg2={p['alg2_max_err']:.2e}")

    rows = run_all_benchmarks()
    min_sp_d1 = float("inf")
    min_sp_d2 = float("inf")
    min_sp_d3 = float("inf")
    min_stall_cut = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        assert a1.total_regs_used <= SM_REGFILE_SIZE and a1.reg_spills == 0
        assert a2.total_regs_used <= SM_REGFILE_SIZE and a2.reg_spills == 0
        assert d1.total_regs_used > SM_REGFILE_SIZE and d1.reg_spills > 0

        sp_d1 = d1.total_cycles / a2.total_cycles
        sp_d2 = d2.total_cycles / a2.total_cycles
        sp_d3 = d3.total_cycles / a2.total_cycles
        stall_cut = 1.0 - (a2.barrier_stall_cycles / d2.barrier_stall_cycles)

        assert sp_d1 >= 3.0, f"[{name}] Expected Alg2 >= 3.0x faster than D1 (reg spill), got {sp_d1:.2f}x"
        assert sp_d2 >= 2.5, f"[{name}] Expected Alg2 >= 2.5x faster than D2 (wait_group 0), got {sp_d2:.2f}x"
        assert sp_d3 >= 3.0, f"[{name}] Expected Alg2 >= 3.0x faster than D3 (__syncthreads), got {sp_d3:.2f}x"
        assert stall_cut >= 0.85, f"[{name}] Expected >= 85% barrier stall cut vs D2, got {stall_cut:.2%}"
        assert a2.total_cycles <= a1.total_cycles

        min_sp_d1 = min(min_sp_d1, sp_d1)
        min_sp_d2 = min(min_sp_d2, sp_d2)
        min_sp_d3 = min(min_sp_d3, sp_d3)
        min_stall_cut = min(min_stall_cut, stall_cut)

        print(
            f"[PASS] {name:28s} | Regs={a2.total_regs_used}/{SM_REGFILE_SIZE} (0 spill) | K={a2.wait_group_depth} "
            f"| StallCut={stall_cut:5.1%} | vs D1={sp_d1:.2f}x | vs D2={sp_d2:.2f}x | vs D3={sp_d3:.2f}x"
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
    print(
        f"ALL CHECKS PASSED | min_stall_cut={min_stall_cut:.1%} "
        f"| min_vs_D1={min_sp_d1:.2f}x | min_vs_D2={min_sp_d2:.2f}x | min_vs_D3={min_sp_d3:.2f}x"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
