"""
frontier-opt-r13-compound-h2o-sink-qjl-kv-engine/verify.py
Standalone verification script confirming:
  1. Pure Lean 4 Init proofs compile cleanly with >= 14 theorems, 0 sorry, 0 custom axioms
  2. Pairwise-disjoint 3-tier partition invariant (zero duplicate KV storage)
  3. > 30x KV-memory collapse at T = 4096, d = 128
  4. QJL 1-bit unbiasedness (|mean_err| < 0.02)
  5. > 0.95 attention output cosine similarity vs Full FP16 KV cache (crushing Sliding-Window)
  6. Full pytest suite passes
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

from sim import run_benchmark


def _strip_lean_comments(src: str) -> str:
    src = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    src = re.sub(r"--[^\n]*", "", src)
    return src


def verify_lean() -> int:
    lean_bin = "/home/spark/.elan/bin/lean"
    proof_path = pathlib.Path(__file__).parent / "proofs.lean"
    code = _strip_lean_comments(proof_path.read_text(encoding="utf-8"))

    assert "import Mathlib" not in code, "Mathlib import forbidden"
    assert not re.search(r"\bsorry\b", code), "Found sorry in proofs.lean"
    assert not re.search(r"^\s*axiom\b", code, re.MULTILINE), "Found custom axiom in proofs.lean"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, re.MULTILINE)
    assert len(theorems) >= 14, f"Expected >= 14 theorems, found {len(theorems)}"

    proc = subprocess.run([lean_bin, str(proof_path)], capture_output=True, text=True)
    assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"
    print(f"[PASS] Lean 4 pure Init verification ({len(theorems)} theorems, 0 sorry, 0 axioms)")
    return len(theorems)


def verify_engine() -> None:
    s = run_benchmark(seq_len=4096, head_dim=128, s_sink=4, b_hh=128, b_rec=60, seed=42)
    assert s.tiers_disjoint, "3-tier partition is NOT pairwise disjoint"
    assert abs(s.qjl_unbiased_mean_err) < 0.02, f"QJL bias too high: {s.qjl_unbiased_mean_err}"

    by_name = {m.name: m for m in s.methods}
    win = by_name["Sliding-Window Only"]
    h2o = by_name["StreamingLLM + H2O (FP16)"]
    comp = by_name["Compound Sink+H2O+QJL-1bit"]

    assert comp.compression_x > 30.0, f"Expected >30x KV compression, got {comp.compression_x:.2f}x"
    assert comp.compression_x > h2o.compression_x * 2.0, "Expected QJL to compound >2x over FP16 H2O"
    assert comp.mean_cosine_sim > 0.95, f"Compound cosine sim < 0.95: {comp.mean_cosine_sim:.5f}"
    assert comp.mean_cosine_sim > win.mean_cosine_sim + 0.15, "Compound did not crush Sliding-Window"

    print(
        f"[PASS] 3-Tier Disjoint Invariant=OK | QJL Unbiased mean_err={s.qjl_unbiased_mean_err:+.5f} "
        f"(vs naive 1-bit bias={s.naive_1bit_bias_err:.4f})"
    )
    print(
        f"[PASS] Compound KV (T=4096, d=128): {comp.compression_x:.2f}x RAM collapse "
        f"({comp.key_mem_bits/(8*1024):.2f} KB vs 1024.00 KB FP16), "
        f"CosSim={comp.mean_cosine_sim:.5f} (vs Sliding-Window={win.mean_cosine_sim:.5f})"
    )


def verify_pytest() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=str(pathlib.Path(__file__).parent),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Pytest failed:\n{proc.stdout}\n{proc.stderr}"
    print(f"[PASS] Pytest: {proc.stdout.strip().splitlines()[-1]}")


def main() -> None:
    t0 = time.perf_counter()
    verify_lean()
    verify_engine()
    verify_pytest()
    print(f"\nALL CHECKS PASSED in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
