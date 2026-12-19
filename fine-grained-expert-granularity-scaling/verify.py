"""
Full verification suite for FineGrain-MoEScale (Wave 28).
Checks Lean 4 proofs (zero sorry, zero Mathlib, zero custom axioms, >=8 theorems)
and all deterministic simulation invariants across 64-512 H100 GPUs.
Exits 0 on PASS.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

from sim import ClusterSpec, MoEConfig, find_optimal_granularity, run_sweep

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


def strip_lean_comments(src: str) -> str:
    """Remove Lean 4 block comments /- ... -/ and line comments -- ..."""
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def verify_lean_proofs() -> int:
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    raw = proofs_path.read_text(encoding="utf-8")
    cleaned = strip_lean_comments(raw)

    assert not re.search(r"\bsorry\b", cleaned), "Found forbidden 'sorry' in proofs.lean"
    assert not re.search(r"\bimport\s+Mathlib\b", cleaned), "Found forbidden 'import Mathlib'"
    assert not re.search(r"\baxiom\b", cleaned), "Found forbidden custom 'axiom' in proofs.lean"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", cleaned, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >=8 theorems, found {len(theorems)}"

    proc = subprocess.run(
        [str(LEAN_BIN), str(proofs_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def verify_simulation() -> None:
    cfg = MoEConfig()
    sweep = run_sweep(gpu_counts=(64, 128, 256, 512), granularities=(1, 2, 4, 8, 16, 32))

    base_total = cfg.base_experts * 3 * cfg.d_model * cfg.base_d_ff
    base_active = cfg.base_topk * 3 * cfg.d_model * cfg.base_d_ff
    base_flops = 6 * cfg.base_topk * cfg.d_model * cfg.base_d_ff

    for gpus, points in sweep.items():
        cluster = ClusterSpec(num_gpus=gpus)

        # 1. Exact parameter and active FLOPs invariance across all G
        for p in points:
            assert p.total_params == base_total, f"Total param drift at G={p.granularity}"
            assert p.active_params == base_active, f"Active param drift at G={p.granularity}"
            assert p.active_flops_per_token == base_flops, f"Active FLOPs drift at G={p.granularity}"

        # 2. Strict combinatorial expressivity growth & validation loss reduction
        for a, b in zip(points, points[1:]):
            assert b.log2_combinations > a.log2_combinations, (
                f"Combinatorial expressivity did not grow: G={a.granularity} -> {b.granularity}"
            )
            assert b.val_loss < a.val_loss, (
                f"Validation loss did not decrease: G={a.granularity} -> {b.granularity}"
            )

        # 3. Strict grouped-GEMM arithmetic intensity drop & H100 ridge-point crossing
        for a, b in zip(points, points[1:]):
            assert b.gemm_arithmetic_intensity < a.gemm_arithmetic_intensity, (
                f"AI did not drop: G={a.granularity} ({a.gemm_arithmetic_intensity:.1f}) -> "
                f"G={b.granularity} ({b.gemm_arithmetic_intensity:.1f})"
            )
        assert not points[0].below_ridge_point, "G=1 should be compute-bound above H100 ridge point"
        assert points[-1].below_ridge_point, (
            f"G=32 AI ({points[-1].gemm_arithmetic_intensity:.1f}) should drop below "
            f"H100 ridge ({cluster.ridge_point_bf16:.1f})"
        )

        # 4. All-to-All fragmentation reduction & latency dominance for FineGrain-MoEScale
        for p in points:
            assert p.a2a_ms_finegrain < p.a2a_ms_naive, (
                f"FineGrain A2A should beat Naive at G={p.granularity}, GPUs={gpus}"
            )
            assert p.total_ms_finegrain < p.total_ms_naive, (
                f"FineGrain total latency should beat Naive at G={p.granularity}, GPUs={gpus}"
            )
            if p.granularity >= 2:
                assert p.a2a_messages_finegrain < p.a2a_messages_naive, (
                    f"Coalesced message count should be strictly lower at G={p.granularity}"
                )

        # 5. Interior hardware-quality optimal granularity G* for FineGrain-MoEScale
        opt_fg = find_optimal_granularity(points, "finegrain")
        opt_nv = find_optimal_granularity(points, "naive")
        assert 1 < opt_fg.granularity < 32, (
            f"Expected interior optimum 1 < G* < 32 on {gpus} GPUs, got G*={opt_fg.granularity}"
        )
        assert opt_fg.qps_finegrain > opt_nv.qps_naive, (
            f"FineGrain optimal QPS ({opt_fg.qps_finegrain:.1f}) must beat Naive ({opt_nv.qps_naive:.1f})"
        )
        # Verify post-crossover drop at G=32
        p32 = points[-1]
        assert opt_fg.qps_finegrain > p32.qps_finegrain, (
            f"Over-segmented G=32 ({p32.qps_finegrain:.1f}) must trail G*={opt_fg.granularity}"
        )

    # 6. Check strong speedup at high granularity on 256-512 GPUs
    p16_256 = [p for p in sweep[256] if p.granularity == 16][0]
    p32_256 = [p for p in sweep[256] if p.granularity == 32][0]
    assert p16_256.finegrain_vs_naive_speedup > 6.0, "Expected >6x speedup at G=16 on 256 H100s"
    assert p32_256.finegrain_vs_naive_speedup > 10.0, "Expected >10x speedup at G=32 on 256 H100s"


def main() -> int:
    t0 = time.perf_counter()
    n_theorems = verify_lean_proofs()
    verify_simulation()
    dt = time.perf_counter() - t0

    sweep = run_sweep()
    opt_64 = find_optimal_granularity(sweep[64], "finegrain")
    opt_512 = find_optimal_granularity(sweep[512], "finegrain")
    nv_512 = find_optimal_granularity(sweep[512], "naive")
    p16_512 = [p for p in sweep[512] if p.granularity == 16][0]
    p32_512 = [p for p in sweep[512] if p.granularity == 32][0]

    print(f"[PASS] Lean 4 proofs verified: {n_theorems} pure Init theorems (0 sorry, 0 Mathlib, 0 axioms)")
    print(
        f"[PASS] Optimal G* = {opt_64.granularity} on 64-512 H100s: "
        f"FineGrain QPS = {opt_512.qps_finegrain:.1f} vs Naive best QPS = {nv_512.qps_naive:.1f} "
        f"(+{100.0*(opt_512.qps_finegrain/nv_512.qps_naive - 1.0):.1f}%)"
    )
    print(
        f"[PASS] High-granularity 512-H100 step speedup: "
        f"G=16 -> {p16_512.finegrain_vs_naive_speedup:.2f}x | "
        f"G=32 -> {p32_512.finegrain_vs_naive_speedup:.2f}x"
    )
    print(
        f"[PASS] H100 BF16 ridge crossover (295.2 FLOPs/B): "
        f"G=1 AI={sweep[512][0].gemm_arithmetic_intensity:.1f} -> "
        f"G=16 AI={p16_512.gemm_arithmetic_intensity:.1f} -> "
        f"G=32 AI={p32_512.gemm_arithmetic_intensity:.1f} (memory-bound)"
    )
    print(f"[PASS] All FineGrain-MoEScale checks passed in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
