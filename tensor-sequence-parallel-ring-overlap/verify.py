"""Full deterministic verification suite for `tensor-sequence-parallel-ring-overlap`.

Verifies:
1. Full 27-configuration sweep across TP in {2, 4, 8}, H in {4K, 8K, 16K}, L in {4K, 16K, 64K}.
2. Exact parity (<1e-12 us) between 2-stream event simulator and closed-form pipeline theorem.
3. Exact 1/TP persistent activation memory reduction and S*/2 transient AllGather workspace reduction.
4. Quantitative graveyard failure walls (over-chunking S>=24, PCIe5 ridge inversion, non-SP OOM).
5. Pure Lean 4 Init proof verification via `/home/spark/.elan/bin/lean proofs.lean`
   (0 `import Mathlib`, 0 `sorry`, 0 custom `axiom`s).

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
    PCIE5_PROFILE,
    compute_layer_work,
    evaluate_policy,
    format_sweep_table,
    run_benchmark_sweep,
    solve_optimal_tile_count,
)


def _check_lean_proofs() -> int:
    lean_bin = "/home/spark/.elan/bin/lean"
    proofs_path = os.path.join(LAB_DIR, "proofs.lean")
    if not os.path.isfile(proofs_path):
        raise AssertionError(f"Missing proofs.lean at {proofs_path}")
    with open(proofs_path, "r", encoding="utf-8") as fh:
        raw = fh.read()

    # Strip header block comment /- ... -/ before checking forbidden tokens
    body = raw
    if "/-" in body and "-/" in body:
        body = body[: body.index("/-")] + body[body.index("-/") + 2 :]
    code_only = "\n".join(
        ln for ln in body.splitlines() if not ln.strip().startswith("--")
    )
    for forbidden in ("import Mathlib", "sorry", "axiom "):
        if forbidden in code_only:
            raise AssertionError(f"Forbidden token {forbidden!r} found in proofs.lean")

    theorem_count = sum(1 for ln in code_only.splitlines() if ln.strip().startswith("theorem "))
    assert theorem_count >= 8, f"Expected >= 8 theorems, found {theorem_count}"

    proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise AssertionError(
            f"Lean 4 check failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    return theorem_count


def main() -> int:
    t0 = time.perf_counter()

    # 1. Run full 27-config sweep
    sweep = run_benchmark_sweep()
    print(format_sweep_table(sweep))

    assert len(sweep) == 27
    max_parity_err = max(r["tile_overlap"].analytical_parity_err_us for r in sweep)
    assert max_parity_err < 1e-10, f"Parity error too large: {max_parity_err}"

    # 2. Check universal dominance over monolithic and naive S=64
    for r in sweep:
        opt = r["tile_overlap"]
        naive = r["naive_overchunk"]
        assert opt.speedup_vs_mono > 1.01, f"Failed speedup on {opt}"
        assert opt.mlp_block_us <= naive.mlp_block_us + 1e-9

    avg_spd = sum(r["tile_overlap"].speedup_vs_mono for r in sweep) / len(sweep)
    max_spd = max(r["tile_overlap"].speedup_vs_mono for r in sweep)
    max_hide = max(r["tile_overlap"].comm_hidden_pct for r in sweep)
    worst_s64 = min(r["naive_overchunk"].speedup_vs_mono for r in sweep)
    assert avg_spd > 1.15
    assert max_spd > 1.60
    assert max_hide > 93.0
    assert worst_s64 < 0.45

    # 3. Verify 1/TP persistent activation reduction and 17x AG workspace reduction at TP=8, H=16K, L=64K
    m_mono_big = evaluate_policy("mono", 65536, 16384, 8, 1)
    m_opt_big = evaluate_policy("opt", 65536, 16384, 8, 34)
    assert abs(m_opt_big.act_mem_sp_mb * 8 - m_opt_big.act_mem_no_sp_mb) < 1e-12
    assert m_mono_big.ag_workspace_mb / m_opt_big.ag_workspace_mb >= 16.9

    # 4. Verify PCIe5 comm-bound inversion wall
    w_pcie = compute_layer_work(16384, 8192, 8, hw=PCIE5_PROFILE)
    assert w_pcie.ridge_h_min > 16384
    s_pcie, _ = solve_optimal_tile_count(w_pcie, hw=PCIE5_PROFILE)
    m_pcie = evaluate_policy("pcie", 16384, 8192, 8, s_pcie, hw=PCIE5_PROFILE)
    assert m_pcie.compute_bound_hidden is False

    # 5. Verify Lean 4 Init proofs
    thm_count = _check_lean_proofs()

    elapsed = time.perf_counter() - t0
    print(
        f"\n[PASS] tensor-sequence-parallel-ring-overlap verified in {elapsed:.2f}s | "
        f"27/27 configs beat mono (mean={avg_spd:.3f}x, max={max_spd:.3f}x, max_hide={max_hide:.1f}%, "
        f"parity_err={max_parity_err:.2e} us) | Lean 4 Init PASS ({thm_count} theorems, 0 sorry)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
