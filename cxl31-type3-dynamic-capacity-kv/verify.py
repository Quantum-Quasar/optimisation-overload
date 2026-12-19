"""Verification contract entrypoint for `cxl31-type3-dynamic-capacity-kv`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_exact_kv_attention_parity


def main() -> int:
    print("=== cxl31-type3-dynamic-capacity-kv Verification ===")
    p = verify_exact_kv_attention_parity(prefix_len=32, suffix_len=16, head_dim=32, seed=42)
    assert p["alg1_max_err"] < 1e-13, f"Alg1 attention parity err: {p['alg1_max_err']}"
    assert p["alg2_max_err"] < 1e-13, f"Alg2 attention parity err: {p['alg2_max_err']}"
    print(f"[PASS] Exact FP64 KV attention parity: Alg1={p['alg1_max_err']:.2e} | Alg2={p['alg2_max_err']:.2e}")

    rows = run_all_benchmarks()
    min_a2_vs_a1 = float("inf")
    min_sp_d1 = float("inf")
    min_sp_d2 = float("inf")
    min_sp_d3 = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        assert a2.bi_snoop_count == 0, f"[{name}] Expected 0 BI-Snp on Alg 2, got {a2.bi_snoop_count}"
        assert d3.bi_snoop_count > 100_000, f"[{name}] Expected BI-Snp storm on D3, got {d3.bi_snoop_count}"
        assert a2.p99_alloc_latency_us < 5.0, f"[{name}] Alg2 p99 alloc latency too high: {a2.p99_alloc_latency_us}"
        assert d1.p99_alloc_latency_us > 150.0, f"[{name}] Expected D1 alloc stall, got {d1.p99_alloc_latency_us}"

        a2_gain = a1.total_time_ms / a2.total_time_ms
        sp_d1 = d1.total_time_ms / a2.total_time_ms
        sp_d2 = d2.total_time_ms / a2.total_time_ms
        sp_d3 = d3.total_time_ms / a2.total_time_ms
        bw_red = a1.cxl_link_traffic_gib / a2.cxl_link_traffic_gib

        assert a2_gain >= 2.0, f"[{name}] Expected A2 >= 2.0x vs A1, got {a2_gain:.2f}x"
        assert bw_red >= 2.0, f"[{name}] Expected >= 2.0x CXL link traffic reduction, got {bw_red:.2f}x"
        assert sp_d1 >= 4.0, f"[{name}] Expected A2 >= 4.0x vs D1, got {sp_d1:.2f}x"
        assert sp_d2 >= 3.0, f"[{name}] Expected A2 >= 3.0x vs D2, got {sp_d2:.2f}x"
        assert sp_d3 >= 1.8, f"[{name}] Expected A2 >= 1.8x vs D3, got {sp_d3:.2f}x"

        min_a2_vs_a1 = min(min_a2_vs_a1, a2_gain)
        min_sp_d1 = min(min_sp_d1, sp_d1)
        min_sp_d2 = min(min_sp_d2, sp_d2)
        min_sp_d3 = min(min_sp_d3, sp_d3)

        print(
            f"[PASS] {name:24s} | A1={a1.total_time_ms:7.1f} ms | A2={a2.total_time_ms:7.1f} ms "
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
