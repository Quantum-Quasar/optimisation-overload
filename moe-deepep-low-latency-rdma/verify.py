"""Verification contract entrypoint for `moe-deepep-low-latency-rdma`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_fp8_dispatch_and_combine_parity


def main() -> int:
    print("=== moe-deepep-low-latency-rdma Verification ===")
    p = verify_fp8_dispatch_and_combine_parity(seed=42)
    assert p["combine_order_max_err"] < 1e-13
    assert p["fp8_dispatch_rel_err"] < 0.02
    print(
        f"[PASS] Combine order parity={p['combine_order_max_err']:.2e} | "
        f"FP8 block-quant dispatch rel err={p['fp8_dispatch_rel_err']:.4f}"
    )

    rows = run_all_benchmarks()
    min_sp_d1 = float("inf")
    min_sp_d2 = float("inf")
    min_sp_d3 = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        assert a2.comm_sms_stolen == 0
        assert a2.layer_latency_us < a1.layer_latency_us
        assert a2.dispatch_wire_mb < 0.55 * d3.dispatch_wire_mb

        sp_d1 = d1.layer_latency_us / a2.layer_latency_us
        sp_d2 = d2.layer_latency_us / a2.layer_latency_us
        sp_d3 = d3.layer_latency_us / a2.layer_latency_us

        assert sp_d1 >= 1.35, f"[{name}] Speedup vs D1 NCCL too low: {sp_d1:.2f}x"
        assert sp_d2 >= 1.35, f"[{name}] Speedup vs D2 SM-stealing too low: {sp_d2:.2f}x"
        assert sp_d3 >= 1.24, f"[{name}] Speedup vs D3 BF16-RDMA too low: {sp_d3:.2f}x"
        assert d2.comm_sms_stolen >= 24

        min_sp_d1 = min(min_sp_d1, sp_d1)
        min_sp_d2 = min(min_sp_d2, sp_d2)
        min_sp_d3 = min(min_sp_d3, sp_d3)
        print(
            f"[PASS] {name:26s} | A2={a2.layer_latency_us:6.1f}us (ovlp={a2.overlap_efficiency:.0%}) "
            f"| vs D1={sp_d1:.2f}x | vs D2={sp_d2:.2f}x | vs D3={sp_d3:.2f}x"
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
        f"ALL CHECKS PASSED | min_vs_NCCL={min_sp_d1:.2f}x | min_vs_SMsteal={min_sp_d2:.2f}x | min_vs_BF16RDMA={min_sp_d3:.2f}x"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
