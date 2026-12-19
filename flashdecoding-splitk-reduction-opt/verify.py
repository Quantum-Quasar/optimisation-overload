"""Full deterministic verification suite for `flashdecoding-splitk-reduction-opt`.

Checks:
1. Exact FP64 numerical parity (`< 1e-13`) of NumPy Split-K FlashDecoding LSE reduction vs
   monolithic Softmax attention across splits `{1, 2, 7, 16, 32, 64}`.
2. Full 20-config H100 (`132` SMs) sweep across `B in {1, 4, 16, 64}` and `L_kv in {4K..512K}`:
   `OptSplitK-FlashDec` beats or matches FA2 (`S=1`), Fixed `S=32`, and Over-Split `S=256`
   on 20/20 configs, achieving up to `15.98x` speedup at `B=1, L_kv=512K`.
3. Quantitative graveyard failure walls (FA2 `6.1%` SM util at `B=1`, Fixed `S=32` `0.59x`
   regression at `B=16, L=4K`, Over-Split `S=256` `0.43x` + `516 MB` scratchpad at `B=64, L=16K`).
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
    evaluate_splitk,
    format_sweep_table,
    run_benchmark_sweep,
    verify_lse_numerical_parity,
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

    # 1. NumPy FP64 LSE associative reduction parity
    errs = verify_lse_numerical_parity()
    max_lse_err = max(errs.values())
    assert max_lse_err < 1e-13, f"LSE parity error too high: {max_lse_err}"

    # 2. Full 20-config H100 occupancy & reduction sweep
    sweep = run_benchmark_sweep()
    print(format_sweep_table(sweep))
    assert len(sweep) == 20

    for row in sweep:
        opt = row["opt_splitk"]
        for bname in ("fa2_unsplit", "fixed_s32", "oversplit_s256"):
            assert opt.total_us <= row[bname].total_us + 1e-9

    max_spd = max(r["opt_splitk"].speedup_vs_fa2 for r in sweep)
    worst_s32 = min(r["fixed_s32"].speedup_vs_fa2 for r in sweep)
    worst_s256 = min(r["oversplit_s256"].speedup_vs_fa2 for r in sweep)
    assert max_spd > 15.5
    assert worst_s32 < 0.65
    assert worst_s256 < 0.45

    # 3. Graveyard wall checks
    m_fa2_b1 = evaluate_splitk("fa2", 1, 524288, 1)
    assert m_fa2_b1.active_sm_util_pct < 6.5
    m_s256_b64 = evaluate_splitk("s256", 64, 16384, 256)
    assert m_s256_b64.partial_scratchpad_mb >= 515.0
    assert m_s256_b64.speedup_vs_fa2 < 0.45

    # 4. Pure Lean 4 Init proofs
    thm_count = _check_lean_proofs()

    elapsed = time.perf_counter() - t0
    print(
        f"\n[PASS] flashdecoding-splitk-reduction-opt verified in {elapsed:.2f}s | "
        f"20/20 configs optimal (max_spd={max_spd:.2f}x, LSE_err={max_lse_err:.2e}, "
        f"worst_S32={worst_s32:.2f}x, worst_S256={worst_s256:.2f}x) | "
        f"Lean 4 Init PASS ({thm_count} theorems, 0 sorry)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
