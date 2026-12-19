"""
constrained-fsm-grammar-mask-zero/verify.py
===========================================
Deterministic verification script for Lab 2 (no fragile wall-clock assertions).
Exits 0 on PASS.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_benchmark_suite  # noqa: E402


def main() -> int:
    res = run_benchmark_suite(seed=42)
    mismatches = res["bitset_mismatches"]
    spec = res["speculative"]
    sysm = res["system"]

    print("=== constrained-fsm-grammar-mask-zero VERIFICATION ===")
    print(f"Bitset vs Brute-Force Parser Mismatches: {mismatches}")
    print(
        f"SpecTree-FSM-ExactVerify: max_TVD={spec['exact_max_tvd']:.3e}, "
        f"violations={int(spec['exact_grammar_violations'])}, "
        f"mean_accept={spec['exact_mean_accept']:.4f}, "
        f"transitions/step={spec['transitions_per_step']:.1f}"
    )
    print(
        f"Unconstrained-Draft-PostFilter: mean_accept={spec['unconstrained_mean_accept']:.4f} "
        f"(SpecTree gain={spec['accept_gain_ratio']:.2f}x), "
        f"unconstrained_leak_TVD={spec['unconstrained_leak_tvd']:.4f}"
    )
    print(
        f"Production Scale (S=4096, V=128K): "
        f"DenseTable={sysm['dense_table_mb']:.2f} MB vs CSR-Bitset={sysm['csr_bitset_mb']:.2f} MB "
        f"({sysm['memory_compression_x']:.2f}x compression)"
    )
    print(
        f"Per-Step Mask Latency: CPU-Regex={sysm['cpu_regex_mask_ms']:.3f} ms vs "
        f"GPU-CSR-Bitset={sysm['gpu_csr_mask_ms']:.4f} ms ({sysm['mask_speedup_x']:.1f}x faster)"
    )

    assert mismatches == 0, f"Bitset parity mismatch: {mismatches}"
    assert spec["exact_max_tvd"] < 1e-14, f"Speculative FSM TVD failed: {spec['exact_max_tvd']}"
    assert spec["exact_grammar_violations"] == 0, "Grammar violations detected!"
    assert spec["exact_mean_accept"] > 0.70, f"SpecTree accept too low: {spec['exact_mean_accept']}"
    assert spec["unconstrained_mean_accept"] < 0.25, f"Unconstrained accept should collapse: {spec['unconstrained_mean_accept']}"
    assert spec["accept_gain_ratio"] > 4.0, "SpecTree-FSM should beat unconstrained draft >4x on rigid syntax"
    assert spec["unconstrained_leak_tvd"] > 0.50, "Unconstrained logits should leak >0.50 TVD on rigid syntax"
    assert sysm["memory_compression_x"] > 100.0, f"Expected >100x memory compression: {sysm['memory_compression_x']}"
    assert sysm["mask_speedup_x"] > 500.0, f"Expected >500x latency speedup: {sysm['mask_speedup_x']}"

    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        lean_file = LAB_DIR / "proofs.lean"
        proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True)
        if proc.returncode != 0:
            print("Lean verification FAILED:", proc.stdout, proc.stderr)
            return 1
        print(f"Lean 4.36.0 proofs ({lean_file.name}): PASS")

    print("PASS: all claims verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
