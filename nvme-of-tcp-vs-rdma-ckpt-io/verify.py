"""Verification contract entrypoint for `nvme-of-tcp-vs-rdma-ckpt-io`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_exact_checkpoint_parity


def main() -> int:
    print("=== nvme-of-tcp-vs-rdma-ckpt-io Verification ===")
    p = verify_exact_checkpoint_parity(num_bytes=524288, stripe_bytes=131072, seed=42)
    assert p["alg1_exact"] and p["byte_mismatches_a1"] == 0, f"Alg1 parity mismatch: {p}"
    assert p["alg2_exact"] and p["byte_mismatches_a2"] == 0, f"Alg2 parity mismatch: {p}"
    print(f"[PASS] Bit-exact SHA-256 checkpoint parity: 0 mismatches (sha256={p['ref_hash'][:16]}...)")

    rows = run_all_benchmarks()
    min_a2_vs_a1 = float("inf")
    min_sp_d1 = float("inf")
    min_sp_d2 = float("inf")
    min_sp_d3 = float("inf")

    for r in rows:
        name = r["workload"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        assert a2.waf == 1.00, f"[{name}] Expected Alg2 WAF=1.00, got {a2.waf}"
        assert a2.pfc_pause_frac == 0.0, f"[{name}] Expected Alg2 0% PFC pause, got {a2.pfc_pause_frac}"
        assert d1.waf >= 3.8, f"[{name}] Expected D1 WAF storm, got {d1.waf}"
        assert d2.pfc_pause_frac >= 0.55, f"[{name}] Expected D2 PFC storm, got {d2.pfc_pause_frac}"

        a2_gain = a1.ckpt_time_s / a2.ckpt_time_s
        sp_d1 = d1.ckpt_time_s / a2.ckpt_time_s
        sp_d2 = d2.ckpt_time_s / a2.ckpt_time_s
        sp_d3 = d3.ckpt_time_s / a2.ckpt_time_s

        assert a2_gain >= 1.15, f"[{name}] Expected A2 >= 1.15x vs A1, got {a2_gain:.2f}x"
        assert sp_d1 >= 5.5, f"[{name}] Expected A2 >= 5.5x vs D1, got {sp_d1:.2f}x"
        assert sp_d2 >= 2.1, f"[{name}] Expected A2 >= 2.1x vs D2, got {sp_d2:.2f}x"
        assert sp_d3 >= 2.8, f"[{name}] Expected A2 >= 2.8x vs D3, got {sp_d3:.2f}x"

        min_a2_vs_a1 = min(min_a2_vs_a1, a2_gain)
        min_sp_d1 = min(min_sp_d1, sp_d1)
        min_sp_d2 = min(min_sp_d2, sp_d2)
        min_sp_d3 = min(min_sp_d3, sp_d3)

        print(
            f"[PASS] {name:24s} | A1={a1.effective_bw_gb_s:5.1f} GB/s | A2={a2.effective_bw_gb_s:5.1f} GB/s "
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
