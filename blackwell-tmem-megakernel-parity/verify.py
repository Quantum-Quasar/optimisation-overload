"""Deterministic verification entrypoint for `blackwell-tmem-megakernel-parity`.

Runs in <20s on CPU, verifies:
  1. Exact RF/TMEM/SMEM conservation & zero-spill feasibility of `TMEM-Fuse-Mega`.
  2. Quantitative speedups vs unfused multi-kernel & Hopper C1 spill baselines across L=4K..256K, B=1..128.
  3. All 4 falsification graveyard dead-ends (`breaks_at` thresholds).
  4. Exact FP64/FP32 numerical parity (0 Quest mismatches, 0 XGrammar violations, 0 Top-p mismatches, TVD < 1e-14).
  5. Lean 4 proof compilation (`blackwell-tmem-megakernel-parity/proofs.lean`, 7 theorems, 0 sorry, 0 axioms).

Exits 0 on PASS, non-zero on FAIL.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from benchmarks import run_benchmark_matrix  # noqa: E402
from hardware_model import (  # noqa: E402
    B200_SPEC,
    H100_SPEC,
    DecodeWorkload,
    allocate_megakernel_resources,
    simulate_decode_step,
)
from parity_sim import run_exact_parity_suite  # noqa: E402


def _find_lean_binary() -> str | None:
    elan_lean = os.path.expanduser("~/.elan/bin/lean")
    if os.path.isfile(elan_lean) and os.access(elan_lean, os.X_OK):
        return elan_lean
    return shutil.which("lean")


def verify_lean_proofs() -> tuple[bool, int, str]:
    proofs_path = os.path.join(_THIS_DIR, "proofs.lean")
    with open(proofs_path, "r", encoding="utf-8") as f:
        src = f.read()

    # Strip Lean block/line comments before static hygiene checks
    import re
    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--[^\n]*", "", code_only)
    for pattern, label in (
        (r"\bsorry\b", "sorry"),
        (r"\bimport\s+Mathlib\b", "import Mathlib"),
        (r"^\s*axiom\b", "axiom"),
    ):
        if re.search(pattern, code_only, flags=re.MULTILINE):
            return False, 0, f"Forbidden token found in proofs.lean: {label!r}"

    theorem_count = sum(1 for line in src.splitlines() if line.lstrip().startswith("theorem "))
    if theorem_count < 6:
        return False, theorem_count, f"Expected >= 6 theorems, found {theorem_count}"

    lean_bin = _find_lean_binary()
    if lean_bin is None:
        return False, theorem_count, "Lean 4 binary not found"

    proc = subprocess.run(
        [lean_bin, proofs_path],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if proc.returncode != 0:
        return False, theorem_count, f"Lean failed: {proc.stderr or proc.stdout}"
    return True, theorem_count, f"{lean_bin} exited 0 ({theorem_count} theorems, 0 sorry, 0 axioms)"


def main() -> int:
    t0 = time.perf_counter()

    # 1. Exact numerical parity gate
    parity = run_exact_parity_suite(seed=2026)
    assert parity.passed, f"Parity suite failed: {parity}"
    assert parity.quest_page_mismatches == 0
    assert parity.max_attn_abs_err_fp64 < 1e-13
    assert parity.max_attn_abs_err_fp32_tmem < 1e-5
    assert parity.xgrammar_mask_violations == 0
    assert parity.topp_token_mismatches == 0
    assert parity.max_prob_tvd < 1e-14

    # 2. Microarchitectural allocator & benchmark verification
    res = run_benchmark_matrix()
    allocs = res["allocs"]  # type: ignore

    # B200 TMEM-Fuse-Mega: zero spills, 224 KB <= 256 KB TMEM, 160 KB <= 228 KB SMEM, eff budget = 312
    b200_mega_alloc = allocs["b200_tmem_mega"]
    assert b200_mega_alloc.feasible_zero_spill
    assert b200_mega_alloc.rf_spill_regs_per_cons_thread == 0
    assert b200_mega_alloc.tmem_used_kb == 224 and b200_mega_alloc.tmem_overflow_kb == 0
    assert b200_mega_alloc.smem_used_kb == 160 and b200_mega_alloc.smem_overflow_kb == 0
    assert 240 <= b200_mega_alloc.effective_cons_budget <= 312

    # Dead End 1: Hopper C1 spill cliff (260 > 232 & > 255 -> 28-reg asym spill, 92-reg uniform spill)
    h100_asym = allocs["h100_asym_mega"]
    h100_uni = allocs["h100_uniform"]
    assert h100_asym.triggers_c1_spill and h100_asym.rf_spill_regs_per_cons_thread == 28
    assert h100_uni.triggers_c1_spill and h100_uni.rf_spill_regs_per_cons_thread == 92
    assert h100_uni.wasted_prod_regs == 16384

    # Dead End 2: Over-fused 3-stage TMEM overflow (336 KB > 256 KB -> 80 KB overflow -> 28-reg RF spill)
    b200_3stg = allocs["b200_overfused_3stage"]
    assert b200_3stg.tmem_used_kb == 336 and b200_3stg.tmem_overflow_kb == 80
    assert b200_3stg.rf_spill_regs_per_cons_thread == 28
    assert b200_3stg.triggers_c1_spill

    # Core latency speedups & slowdowns across L=4K..256K (B=32)
    core_rows = res["core_rows"]  # type: ignore
    for row in core_rows:
        assert row["b200_speedup_vs_unfused"] >= 1.15, f"Expected B200 speedup >=1.15x: {row}"
        assert row["b200_3stage_slowdown_vs_2stage"] >= 5.0, f"Expected 3-stage cliff >=5x: {row}"
        assert row["h100_mega_slowdown_vs_unfused"] >= 2.9, f"Expected H100 C1 slowdown >=2.9x: {row}"

    # Dead End 3: Tiny-grid underutilization on B=1, L=256K (static inverts slower than unfused; AdaSplit-KV recovers)
    w_tiny = DecodeWorkload(batch_size=1, seq_len=262144)
    t_unf = simulate_decode_step(B200_SPEC, w_tiny, "unfused_multi_kernel")
    t_stat = simulate_decode_step(B200_SPEC, w_tiny, "tmem_fuse_mega_static_grid")
    t_mega = simulate_decode_step(B200_SPEC, w_tiny, "tmem_fuse_mega")
    assert t_stat.sm_utilization < 0.06
    assert t_stat.total_us > t_unf.total_us * 1.45, "Expected static persistent inversion on tiny grid"
    assert t_mega.split_kv == 18 and t_mega.sm_utilization > 0.95
    assert t_stat.total_us / t_mega.total_us > 4.0
    assert t_unf.total_us / t_mega.total_us > 2.7

    # Dead End 4: Uniform no-setmaxnreg in high-state grammar mode (R_base=184 > 168 -> 16-reg spill)
    hs = res["high_state_ablation"]  # type: ignore
    assert hs["b200_high_mega_spill_regs"] == 0
    assert hs["b200_high_uniform_spill_regs"] == 16
    assert hs["b200_high_uniform_wasted_prod_regs"] == 16384
    assert hs["b200_high_uniform_slowdown"] >= 3.5

    # 3. Lean 4 proof compilation check
    lean_ok, thm_count, lean_msg = verify_lean_proofs()
    assert lean_ok, f"Lean verification failed: {lean_msg}"

    elapsed = time.perf_counter() - t0
    assert elapsed < 20.0, f"Verification exceeded 20s budget: {elapsed:.2f}s"

    row_4k = core_rows[0]
    row_64k = core_rows[2]
    row_256k = core_rows[4]
    print("PASS: blackwell-tmem-megakernel-parity verification succeeded")
    print(f"  Elapsed: {elapsed:.2f}s (< 20s CPU budget)")
    print(
        f"  Parity ({parity.num_cases} cases): quest_mismatch={parity.quest_page_mismatches}, "
        f"fp64_err={parity.max_attn_abs_err_fp64:.2e}, fp32_tmem_err={parity.max_attn_abs_err_fp32_tmem:.2e}, "
        f"mask_viol={parity.xgrammar_mask_violations}, tok_mismatch={parity.topp_token_mismatches}, "
        f"tvd={parity.max_prob_tvd:.2e}"
    )
    print(
        f"  B200 TMEM-Fuse-Mega (B=32): 4K={row_4k['b200_tmem_mega_us']:.2f}us ({row_4k['b200_speedup_vs_unfused']:.2f}x vs unfused), "
        f"64K={row_64k['b200_tmem_mega_us']:.2f}us ({row_64k['b200_speedup_vs_unfused']:.2f}x), "
        f"256K={row_256k['b200_tmem_mega_us']:.2f}us ({row_256k['b200_speedup_vs_unfused']:.2f}x)"
    )
    print(
        f"  Hopper C1 Spill Cliff (B=32): 4K={row_4k['h100_mega_slowdown_vs_unfused']:.2f}x slower, "
        f"64K={row_64k['h100_mega_slowdown_vs_unfused']:.2f}x slower, "
        f"256K={row_256k['h100_mega_slowdown_vs_unfused']:.2f}x slower (28-reg asym / 92-reg uniform spill)"
    )
    print(
        f"  3-Stage TMEM Overflow (336KB > 256KB): {row_64k['b200_3stage_slowdown_vs_2stage']:.2f}x slower at 64K "
        f"(80KB overflow -> 28-reg RF spill)"
    )
    print(
        f"  Tiny-Grid Inversion (B=1, L=256K): static={t_stat.total_us:.2f}us ({t_stat.sm_utilization*100:.2f}% util, "
        f"{t_stat.total_us/t_unf.total_us:.2f}x slower than unfused) -> AdaSplit-KV={t_mega.total_us:.2f}us "
        f"({t_mega.sm_utilization*100:.2f}% util, {t_stat.total_us/t_mega.total_us:.2f}x recovery)"
    )
    print(f"  Lean 4 Proofs: {lean_msg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
