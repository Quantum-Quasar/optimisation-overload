"""Full deterministic verification suite for `test-time-training-ttt-linear-hidden`.

Checks:
1. Exact FP64 Primal-vs-Dual mini-batch equivalence (`< 1e-13`) across `b in {1, 16, 32, 64}`.
2. Inner-loop spectral stability boundary `0 < eta < 2/L` (`eta*L = 2.05` MSE spike,
   `eta*L >= 2.50` exponential blowup vs `TTTChunk-StableOpt` bounded contraction).
3. H100 roofline chunk throughput (`15.22x` at `b=16`, `28.95x` at `b=32`, `52.70x` at `b=64`
   vs `b=1` sequential TTT) and exact `1,024x` `O(1)` memory reduction vs `O(L)` KV cache at 64K.
4. Pure Lean 4 `Init` proof verification via `/home/spark/.elan/bin/lean proofs.lean`
   (`0 import Mathlib`, `0 sorry`, `0 custom axioms`).

Exits 0 on PASS.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from sim import (
    format_chunk_table,
    run_chunk_sweep,
    run_stability_sweep,
    verify_primal_dual_equivalence,
)


def _check_lean_proofs() -> int:
    lean_bin = "/home/spark/.elan/bin/lean"
    proofs_path = os.path.join(LAB_DIR, "proofs.lean")
    if not os.path.isfile(proofs_path):
        raise AssertionError(f"Missing proofs.lean at {proofs_path}")
    with open(proofs_path, "r", encoding="utf-8") as fh:
        raw = fh.read()

    body = raw
    if "/-" in body and "-/" in body:
        body = body[: body.index("/-")] + body[body.index("-/") + 2 :]
    code_only = "\n".join(
        ln for ln in body.splitlines() if not ln.strip().startswith("--")
    )
    for forbidden in ("import Mathlib", "sorry", "axiom "):
        if forbidden in code_only:
            raise AssertionError(f"Forbidden token {forbidden!r} found in proofs.lean")

    thm_count = sum(1 for ln in code_only.splitlines() if ln.strip().startswith("theorem "))
    assert thm_count >= 8, f"Expected >= 8 theorems, found {thm_count}"

    proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise AssertionError(
            f"Lean 4 check failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    return thm_count


def main() -> int:
    t0 = time.perf_counter()

    # 1. Exact Primal-vs-Dual parity
    eq = verify_primal_dual_equivalence()
    max_o_err = max(v[0] for v in eq.values())
    max_w_err = max(v[1] for v in eq.values())
    assert max_o_err < 1e-13 and max_w_err < 1e-13

    # 2. Inner-loop stability boundary
    stab = {r.label: r for r in run_stability_sweep()}
    assert not stab["tttchunk_stableopt"].diverged
    assert stab["fixed_etaL_2.05"].final_mse > 10.0 * stab["fixed_etaL_1.90"].final_mse
    assert stab["fixed_etaL_2.50"].diverged
    assert stab["fixed_etaL_3.00"].diverged

    # 3. H100 chunk throughput & memory sweep
    chunks = run_chunk_sweep()
    print(format_chunk_table(chunks))
    cmap = {r.chunk_size: r for r in chunks}
    assert cmap[16].speedup_vs_seq_b1 >= 15.0
    assert cmap[32].speedup_vs_seq_b1 >= 28.0
    assert cmap[64].speedup_vs_seq_b1 >= 52.0
    assert abs(cmap[64].mem_reduction_x - 1024.0) < 1e-9
    assert cmap[512].online_mse > 10.0 * cmap[64].online_mse

    # 4. Pure Lean 4 Init proofs
    thm_count = _check_lean_proofs()

    elapsed = time.perf_counter() - t0
    print(
        f"\n[PASS] test-time-training-ttt-linear-hidden verified in {elapsed:.2f}s | "
        f"Primal-Dual err=({max_o_err:.2e}, {max_w_err:.2e}) | "
        f"b=64 speedup={cmap[64].speedup_vs_seq_b1:.2f}x vs b=1 | MemRed=1024x | "
        f"Lean 4 Init PASS ({thm_count} theorems, 0 sorry)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
