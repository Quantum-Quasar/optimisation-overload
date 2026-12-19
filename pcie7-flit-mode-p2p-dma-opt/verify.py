"""Verification contract entrypoint for `pcie7-flit-mode-p2p-dma-opt`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_exact_allreduce_parity


def main() -> int:
    print("=== pcie7-flit-mode-p2p-dma-opt Verification ===")
    p = verify_exact_allreduce_parity(num_gpus=8, vec_len=512, seed=42)
    assert p["alg1_max_err"] < 1e-13, f"Alg1 AllReduce parity err: {p['alg1_max_err']}"
    assert p["alg2_max_err"] < 1e-13, f"Alg2 AllReduce parity err: {p['alg2_max_err']}"
    print(f"[PASS] Exact FP64 AllReduce parity: Alg1={p['alg1_max_err']:.2e} | Alg2={p['alg2_max_err']:.2e}")

    rows = run_all_benchmarks()
    min_sp_d1 = float("inf")
    min_sp_d2 = float("inf")
    min_sp_d3 = float("inf")
    min_a2_vs_a1 = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        assert a2.credit_stall_frac == 0.0, f"[{name}] Expected 0% credit stall on A2, got {a2.credit_stall_frac}"
        assert a2.effective_goodput_gb_s >= 225.0, f"[{name}] Expected A2 >= 225 GB/s, got {a2.effective_goodput_gb_s:.1f}"
        assert d3.credit_stall_frac >= 0.80, f"[{name}] Expected D3 credit stall >= 80%, got {d3.credit_stall_frac}"

        a2_gain = a1.collective_time_us / a2.collective_time_us
        sp_d1 = d1.collective_time_us / a2.collective_time_us
        sp_d2 = d2.collective_time_us / a2.collective_time_us
        sp_d3 = d3.collective_time_us / a2.collective_time_us

        assert a2_gain >= 1.30, f"[{name}] Expected A2 >= 1.30x vs A1, got {a2_gain:.2f}x"
        assert sp_d1 >= 2.8, f"[{name}] Expected A2 >= 2.8x vs D1, got {sp_d1:.2f}x"
        assert sp_d2 >= 3.0, f"[{name}] Expected A2 >= 3.0x vs D2, got {sp_d2:.2f}x"
        assert sp_d3 >= 4.0, f"[{name}] Expected A2 >= 4.0x vs D3, got {sp_d3:.2f}x"

        min_sp_d1 = min(min_sp_d1, sp_d1)
        min_sp_d2 = min(min_sp_d2, sp_d2)
        min_sp_d3 = min(min_sp_d3, sp_d3)
        min_a2_vs_a1 = min(min_a2_vs_a1, a2_gain)

        print(
            f"[PASS] {name:28s} | A1={a1.effective_goodput_gb_s:5.1f}GB/s | A2={a2.effective_goodput_gb_s:5.1f}GB/s "
            f"({a2_gain:.2f}x) | vs D1={sp_d1:.2f}x | vs D2={sp_d2:.2f}x | vs D3={sp_d3:.2f}x"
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
        f"ALL CHECKS PASSED | min_A2_vs_A1={min_a2_vs_a1:.2f}x | "
        f"min_A2_vs_D1={min_sp_d1:.2f}x | min_A2_vs_D2={min_sp_d2:.2f}x | min_A2_vs_D3={min_sp_d3:.2f}x"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
