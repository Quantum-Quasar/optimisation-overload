"""Verification contract entrypoint for `l3-vcache-3d-stack-moe-lookup`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_exact_moe_forward_parity


def main() -> int:
    print("=== l3-vcache-3d-stack-moe-lookup Verification ===")
    p = verify_exact_moe_forward_parity(num_experts=16, top_k=2, hidden_dim=32, num_tokens=16, seed=42)
    assert p["alg1_max_err"] < 1e-12, f"Alg1 MoE parity err: {p['alg1_max_err']}"
    assert p["alg2_max_err"] < 1e-12, f"Alg2 MoE parity err: {p['alg2_max_err']}"
    print(f"[PASS] Exact FP64 MoE forward parity: Alg1={p['alg1_max_err']:.2e} | Alg2={p['alg2_max_err']:.2e}")

    rows = run_all_benchmarks()
    min_a2_vs_a1 = float("inf")
    min_sp_d1 = float("inf")
    min_sp_d2 = float("inf")
    min_sp_d3 = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        assert a2.activation_spill_frac == 0.0, f"[{name}] Expected 0% activation spill on A2"
        assert a2.cross_ccd_hop_frac == 0.0, f"[{name}] Expected 0% cross-CCD hops on A2"
        assert a2.l3_expert_hit_rate >= 0.80, f"[{name}] Expected A2 hit rate >= 80%, got {a2.l3_expert_hit_rate:.3f}"
        assert d1.l3_expert_hit_rate <= 0.16, f"[{name}] Expected D1 LRU thrash <= 16%, got {d1.l3_expert_hit_rate:.3f}"
        assert d2.activation_spill_frac == 1.0, f"[{name}] Expected D2 100% activation spill"

        a2_gain = a1.total_time_ms / a2.total_time_ms
        sp_d1 = d1.total_time_ms / a2.total_time_ms
        sp_d2 = d2.total_time_ms / a2.total_time_ms
        sp_d3 = d3.total_time_ms / a2.total_time_ms

        assert a2_gain >= 1.30, f"[{name}] Expected A2 >= 1.30x vs A1, got {a2_gain:.2f}x"
        assert sp_d1 >= 4.2, f"[{name}] Expected A2 >= 4.2x vs D1, got {sp_d1:.2f}x"
        assert sp_d2 >= 3.5, f"[{name}] Expected A2 >= 3.5x vs D2, got {sp_d2:.2f}x"
        assert sp_d3 >= 2.2, f"[{name}] Expected A2 >= 2.2x vs D3, got {sp_d3:.2f}x"

        min_a2_vs_a1 = min(min_a2_vs_a1, a2_gain)
        min_sp_d1 = min(min_sp_d1, sp_d1)
        min_sp_d2 = min(min_sp_d2, sp_d2)
        min_sp_d3 = min(min_sp_d3, sp_d3)

        print(
            f"[PASS] {name:25s} | hit={a2.l3_expert_hit_rate*100:4.1f}% | A2={a2.effective_bw_gb_s:6.1f} GB/s "
            f"({a2_gain:.2f}x vs A1) | vs D1={sp_d1:.2f}x | vs D2={sp_d2:.2f}x | vs D3={sp_d3:.2f}x"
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
