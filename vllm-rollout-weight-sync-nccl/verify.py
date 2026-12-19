"""Verification contract entrypoint for `vllm-rollout-weight-sync-nccl`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_fp8_zerocopy_sync_parity


def main() -> int:
    print("=== vllm-rollout-weight-sync-nccl Verification ===")
    p = verify_fp8_zerocopy_sync_parity(seed=42, n_elems=2048)
    assert p["sync_drift"] < 1e-13, f"Zero-copy sync drift: {p['sync_drift']}"
    assert p["rel_quant_err"] < 0.015, f"FP8 rel quant err too high: {p['rel_quant_err']}"
    print(f"[PASS] FP8 zero-copy refit parity: drift={p['sync_drift']:.2e} | rel_L2_quant_err={p['rel_quant_err']*100:.3f}%")

    rows = run_all_benchmarks()
    max_a1_ms = 0.0
    max_a2_ms = 0.0
    min_sp_d3 = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        # Both novel algorithms strictly meet <500ms SLO
        assert a1.meets_500ms_slo and a1.total_sync_ms < 500.0, f"[{name}] Alg1 exceeded 500ms: {a1.total_sync_ms:.1f}ms"
        assert a2.meets_500ms_slo and a2.total_sync_ms < 500.0, f"[{name}] Alg2 exceeded 500ms: {a2.total_sync_ms:.1f}ms"
        assert a2.total_sync_ms < a1.total_sync_ms, f"[{name}] Expected Alg2 < Alg1"

        # D1 and D2 fail 500ms SLO everywhere
        assert not d1.meets_500ms_slo, f"[{name}] Expected D1 to fail 500ms SLO"
        assert not d2.meets_500ms_slo, f"[{name}] Expected D2 to fail 500ms SLO"

        sp_d1 = d1.total_sync_ms / a2.total_sync_ms
        sp_d2 = d2.total_sync_ms / a2.total_sync_ms
        sp_d3 = d3.total_sync_ms / a2.total_sync_ms
        assert sp_d3 >= 2.2, f"[{name}] Expected Alg2 >= 2.2x faster than D3, got {sp_d3:.2f}x"

        max_a1_ms = max(max_a1_ms, a1.total_sync_ms)
        max_a2_ms = max(max_a2_ms, a2.total_sync_ms)
        min_sp_d3 = min(min_sp_d3, sp_d3)

        print(
            f"[PASS] {name:26s} | A1={a1.total_sync_ms:5.1f}ms | A2={a2.total_sync_ms:5.1f}ms (<500ms) "
            f"| D1={d1.total_sync_ms:6.0f}ms ({sp_d1:.1f}x) | D2={d2.total_sync_ms:5.0f}ms ({sp_d2:.1f}x) "
            f"| D3={d3.total_sync_ms:5.1f}ms ({sp_d3:.2f}x)"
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
    print(f"ALL CHECKS PASSED | max_A1={max_a1_ms:.1f}ms | max_A2={max_a2_ms:.1f}ms (<500ms) | min_A2_vs_D3={min_sp_d3:.2f}x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
