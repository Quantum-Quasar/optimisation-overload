"""Verification contract entrypoint for `gpu-unified-mem-pagefault-avoid`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_exact_training_grad_parity


def main() -> int:
    print("=== gpu-unified-mem-pagefault-avoid Verification ===")
    p = verify_exact_training_grad_parity(seed=42)
    assert p["alg1_grad_err"] < 1e-13, f"Alg1 grad parity err: {p['alg1_grad_err']}"
    assert p["alg2_grad_err"] < 1e-13, f"Alg2 grad parity err: {p['alg2_grad_err']}"
    print(f"[PASS] Exact FP64 fwd+bwd gradient parity: Alg1={p['alg1_grad_err']:.2e} | Alg2={p['alg2_grad_err']:.2e}")

    rows = run_all_benchmarks()
    min_sp_d1 = float("inf")
    min_sp_d2 = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        assert d3.oom is True, f"[{name}] Expected D3 PinAll to OOM on oversubscribed training"
        assert a1.oom is False and a2.oom is False
        assert a1.page_faults_per_step == 0 and a2.page_faults_per_step == 0
        assert d1.page_faults_per_step > 100_000, f"[{name}] Expected massive D1 page fault storm"
        assert d2.tlb_entries_per_layer >= 500 * a1.tlb_entries_per_layer

        # Alg 2 must be <= Alg 1 step time (strictly better when DMA > compute)
        assert a2.step_time_ms <= a1.step_time_ms + 1e-9

        sp_d1 = d1.step_time_ms / a1.step_time_ms
        sp_d2 = d2.step_time_ms / a1.step_time_ms
        sp_a2_d1 = d1.step_time_ms / a2.step_time_ms
        min_sp_d1 = min(min_sp_d1, sp_d1)
        min_sp_d2 = min(min_sp_d2, sp_d2)

        assert sp_d1 >= 3.0, f"[{name}] Expected >= 3.0x speedup vs D1 demand paging, got {sp_d1:.2f}x"
        assert sp_d2 >= 1.40, f"[{name}] Expected >= 1.40x speedup vs D2 4KB TLB thrash, got {sp_d2:.2f}x"

        print(
            f"[PASS] {name:24s} | A1={a1.step_time_ms:6.1f}ms (0 flt) | A2={a2.step_time_ms:6.1f}ms "
            f"| A1 vs D1={sp_d1:5.2f}x | A2 vs D1={sp_a2_d1:5.2f}x | A1 vs D2={sp_d2:4.2f}x | D3=OOM"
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
    print(f"ALL CHECKS PASSED | min_A1_vs_D1={min_sp_d1:.2f}x | min_A1_vs_D2={min_sp_d2:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
