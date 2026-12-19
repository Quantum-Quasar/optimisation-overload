"""Full deterministic verification suite for `ring-attention-load-balance-causal`.

Checks:
  1. Lean 4 proof compilation (`proofs.lean`, >=8 theorems, 0 sorry, 0 Mathlib, 0 custom axioms).
  2. Exact causal FLOP conservation & exact 1.0000x ZigZag balance across N=8..128, L=32K..1M.
  3. Speedup gates vs Naive Contiguous Ring and Unpacked Striped Ring on single-doc & packed workloads.
  4. Async P2P comm-compute overlap hiding & graveyard failure modes.

Exits 0 on PASS, non-zero on FAIL.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from sim import run_sweep, simulate_ring_attention  # noqa: E402


def verify_lean() -> tuple[bool, int, str]:
    proofs_path = os.path.join(_DIR, "proofs.lean")
    with open(proofs_path, "r", encoding="utf-8") as f:
        src = f.read()

    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--[^\n]*", "", code_only)
    for pattern, label in (
        (r"\bsorry\b", "sorry"),
        (r"\bimport\s+Mathlib\b", "import Mathlib"),
        (r"^\s*axiom\b", "axiom"),
    ):
        if re.search(pattern, code_only, flags=re.MULTILINE):
            return False, 0, f"Forbidden token in proofs.lean: {label}"

    thm_count = sum(1 for line in code_only.splitlines() if line.lstrip().startswith("theorem "))
    if thm_count < 8:
        return False, thm_count, f"Expected >= 8 theorems, found {thm_count}"

    lean_bin = "/home/spark/.elan/bin/lean"
    if not (os.path.isfile(lean_bin) and os.access(lean_bin, os.X_OK)):
        lean_bin = shutil.which("lean") or ""
    if not lean_bin:
        return False, thm_count, "Lean 4 binary not found"

    proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True, timeout=30, check=False)
    if proc.returncode != 0:
        return False, thm_count, f"Lean failed: {proc.stderr or proc.stdout}"
    return True, thm_count, f"{lean_bin} exited 0 ({thm_count} theorems, 0 sorry, 0 axioms)"


def main() -> int:
    t0 = time.perf_counter()

    # 1. Lean 4 proofs
    lean_ok, thm_count, lean_msg = verify_lean()
    assert lean_ok, lean_msg

    # 2. Full sweep checks (N=8..128, L=32K..1M)
    sweep = run_sweep()
    s_rows = sweep["single_doc"]
    p_rows = sweep["heterogeneous_packed"]

    for r in s_rows:
        assert abs(r["zz_imb"] - 1.0) < 1e-12
        assert r["zz_vs_naive_speedup"] >= 1.85
        assert r["zz_vs_strip_speedup"] >= 1.25
        assert r["zz_comm_hidden_pct"] >= 99.99

    for r in p_rows:
        assert r["zz_imb"] < 1.05
        assert r["naive_imb"] > 2.2
        assert r["strip_imb"] > 1.25
        assert r["zz_vs_naive_speedup"] >= 2.15
        assert r["zz_vs_strip_speedup"] >= 1.30

    # 3. Graveyard quantitative checks
    # (a) Non-overlapped ring penalty at N=128, L=1M
    zz_ov = simulate_ring_attention(128, 1048576, "zigzag_ring_causal", "single_doc", overlap_enabled=True)
    zz_no = simulate_ring_attention(128, 1048576, "zigzag_ring_causal", "single_doc", overlap_enabled=False)
    no_ov_slowdown = zz_no.total_step_ms / zz_ov.total_step_ms
    assert no_ov_slowdown > 1.40

    # (b) Over-striping (S=64) tile-underfill penalty at N=32, L=262K
    s64 = simulate_ring_attention(32, 262144, "unpacked_striped", "single_doc", stripes_per_gpu=64)
    zz32 = simulate_ring_attention(32, 262144, "zigzag_ring_causal", "single_doc")
    s64_slowdown = s64.total_step_ms / zz32.total_step_ms
    assert s64_slowdown > 1.15

    elapsed = time.perf_counter() - t0
    s_128 = s_rows[-1]
    p_128 = p_rows[-1]
    print("PASS: ring-attention-load-balance-causal verification succeeded")
    print(f"  Elapsed: {elapsed:.2f}s")
    print(f"  Lean 4: {lean_msg}")
    print(
        f"  Single-Doc (N=128, L=1M): ZZ={s_128['zz_ms']:.3f}ms (1.0000x imb, 100.0% comm hidden) "
        f"vs Naive={s_128['naive_ms']:.3f}ms ({s_128['zz_vs_naive_speedup']:.3f}x), "
        f"vs Striped={s_128['strip_ms']:.3f}ms ({s_128['zz_vs_strip_speedup']:.3f}x)"
    )
    print(
        f"  Packed (N=128, L=1M): ZZ={p_128['zz_ms']:.3f}ms ({p_128['zz_imb']:.4f}x imb, {p_128['zz_comm_hidden_pct']:.1f}% comm hidden) "
        f"vs Naive={p_128['naive_ms']:.3f}ms ({p_128['zz_vs_naive_speedup']:.3f}x), "
        f"vs Striped={p_128['strip_ms']:.3f}ms ({p_128['zz_vs_strip_speedup']:.3f}x)"
    )
    print(
        f"  Graveyard Checks: No-Overlap slowdown={no_ov_slowdown:.3f}x (N=128,1M); "
        f"Over-Striping S=64 slowdown={s64_slowdown:.3f}x (N=32,256K)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
