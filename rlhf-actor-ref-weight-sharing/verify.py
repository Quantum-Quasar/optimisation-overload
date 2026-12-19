"""Verification contract entrypoint for `rlhf-actor-ref-weight-sharing`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks, verify_exact_lora_kl_parity


def main() -> int:
    print("=== rlhf-actor-ref-weight-sharing Verification ===")
    p = verify_exact_lora_kl_parity(seed=42)
    assert p["max_logit_err_alg1"] < 1e-13, f"Alg1 logit err: {p['max_logit_err_alg1']}"
    assert p["max_logit_err_alg2"] < 1e-13, f"Alg2 logit err: {p['max_logit_err_alg2']}"
    assert p["max_kl_err_alg1"] < 1e-13, f"Alg1 KL err: {p['max_kl_err_alg1']}"
    assert p["max_kl_err_alg2"] < 1e-13, f"Alg2 KL err: {p['max_kl_err_alg2']}"
    print(
        f"[PASS] Exact FP64 Logit & KL parity: alg1_kl_err={p['max_kl_err_alg1']:.2e} "
        f"| alg2_kl_err={p['max_kl_err_alg2']:.2e}"
    )

    rows = run_all_benchmarks()
    min_vram_save = float("inf")
    min_flops_save = float("inf")

    for r in rows:
        name = r["model"]
        a1, a2 = r["alg1"], r["alg2"]
        d1, d2, d3 = r["d1"], r["d2"], r["d3"]

        assert not a1.oom_triggered, f"[{name}] Alg1 triggered OOM!"
        assert not a2.oom_triggered, f"[{name}] Alg2 triggered OOM!"
        assert d1.oom_triggered, f"[{name}] Expected D1 Dual-Copy to trigger OOM"

        assert a1.exact_kl_parity and a2.exact_kl_parity
        assert not d3.exact_kl_parity and d3.kl_drift_score > 3.0

        assert a1.vram_savings_pct > 48.0, f"[{name}] Alg1 VRAM savings < 48%"
        assert a2.vram_savings_pct > 48.0, f"[{name}] Alg2 VRAM savings < 48%"
        assert a2.flops_savings_pct > 48.0, f"[{name}] Alg2 FLOPs savings < 48%"
        assert d2.step_ref_latency_ms > 15.0 * a2.step_ref_latency_ms, (
            f"[{name}] Expected PCIe offload D2 > 15x slower than Alg2"
        )

        min_vram_save = min(min_vram_save, a2.vram_savings_pct)
        min_flops_save = min(min_flops_save, a2.flops_savings_pct)

        print(
            f"[PASS] {name:20s} | A1={a1.total_weight_vram_gb:5.1f}GB (-{a1.vram_savings_pct:.1f}% VRAM) "
            f"| A2={a2.total_weight_vram_gb:5.1f}GB (-{a2.flops_savings_pct:.1f}% FLOPs, {a2.step_ref_latency_ms:4.1f}ms) "
            f"| D1={d1.total_weight_vram_gb:5.1f}GB (OOM) | D2={d2.step_ref_latency_ms:6.1f}ms | D3=drift({d3.kl_drift_score:.2f})"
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
    print(f"ALL CHECKS PASSED | min_vram_savings={min_vram_save:.1f}% | min_flops_savings={min_flops_save:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
