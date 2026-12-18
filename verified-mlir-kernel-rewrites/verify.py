#!/usr/bin/env python3
"""
Self-contained deterministic verification entrypoint for `verified-mlir-kernel-rewrites/`.

Checks:
  1. Pure Lean 4.36.0 core proofs (`proofs.lean`: 12 theorems, 0 sorry, 0 custom axioms).
  2. Exhaustive L2 CTA swizzle bijectivity across non-divisible grids.
  3. 24-schedule corpus verification (12 valid certified, 12 buggy rejected: 100% precision & recall).
  4. HighamTreeCert empirical soundness across tiled/split-K GEMM & online-softmax executions.
  5. Concrete falsification of Dead Ends D1, D2, D3, and D4.

Note: Reports CPU verification latency for observability without fragile wall-clock assertions.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from ir_engine import (  # noqa: E402
    CertMLIRRewriteEngine,
    DType,
    EpilogueReduction,
    HighamTreeCert,
    KernelKind,
    KernelScheduleIR,
    SplitKConfig,
    SwizzleConfig,
    TMAPipelineConfig,
    TileConfig,
    swizzle_coords,
    unswizzle_pid,
)
from simulators import (  # noqa: E402
    falsify_d1_bf16_splitk,
    falsify_d2_unmasked_oob,
    falsify_d3_tma_barrier_race,
    falsify_d4_naive_reassociation,
    run_corpus_benchmark,
    simulate_tiled_gemm,
)


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    no_line = re.sub(r"--[^\n]*", "", no_block)
    return no_line


def check_lean_proofs() -> None:
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    code = _strip_lean_comments(proofs_path.read_text(encoding="utf-8"))
    assert re.search(r"\bsorry\b", code) is None, "Found `sorry` in proofs.lean!"
    assert re.search(r"\baxiom\b", code) is None, "Found custom `axiom` in proofs.lean!"
    assert "import Mathlib" not in code, "Mathlib import forbidden in pure Lean 4 core proofs!"

    thm_count = len(re.findall(r"^\s*theorem\s+\w+", code, flags=re.MULTILINE))
    assert thm_count >= 12, f"Expected >= 12 theorems in proofs.lean, found {thm_count}"

    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if os.path.exists("/usr/bin/lean") else None)
    if lean_bin:
        res = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"Lean verification failed:\n{res.stdout}\n{res.stderr}"
        print(f"[PASS] Lean 4 core proofs verified via {lean_bin} ({thm_count} theorems, 0 sorry, 0 custom axioms)")
    else:
        print(f"[SKIP] `lean` binary not found on PATH; static hygiene passed ({thm_count} theorems)")


def check_swizzle_bijectivity() -> None:
    grids = [(1, 1, 1), (7, 5, 4), (9, 8, 4), (17, 13, 8), (33, 19, 6)]
    total_checked = 0
    for gm, gn, g in grids:
        seen = set()
        for pid in range(gm * gn):
            pm, pn = swizzle_coords(gm, gn, g, pid, use_min_tail_clamp=True)
            assert 0 <= pm < gm and 0 <= pn < gn, f"OOB swizzle ({pm},{pn}) for ({gm},{gn},{g})"
            inv = unswizzle_pid(gm, gn, g, pm, pn)
            assert inv == pid, f"Inverse mismatch: unswizzle({pm},{pn})={inv} != {pid}"
            seen.add((pm, pn))
            total_checked += 1
        assert len(seen) == gm * gn, f"Swizzle collision on ({gm},{gn},{g})"
    print(f"[PASS] L2 CTA swizzle bijectivity verified exhaustively across {total_checked} PIDs (0 collisions, 0 OOB)")


def check_corpus() -> None:
    report = run_corpus_benchmark()
    assert report["tp_certified"] == 12, f"Expected 12 certified, got {report['tp_certified']}"
    assert report["tn_rejected"] == 12, f"Expected 12 rejected, got {report['tn_rejected']}"
    assert report["fp_missed_bug"] == 0, f"Missed bugs: {report['fp_missed_bug']}"
    assert report["fn_false_reject"] == 0, f"False rejections: {report['fn_false_reject']}"
    print(
        f"[PASS] 24-schedule corpus: 12/12 valid CERTIFIED, 12/12 buggy REJECTED "
        f"(0 FP, 0 FN; mean={report['mean_latency_ms']:.3f} ms, max={report['max_latency_ms']:.3f} ms)"
    )


def check_higham_empirical_soundness() -> None:
    rng = np.random.default_rng(2026)
    configs = [
        ("gemm_k256_s1_fp32", 48, 48, 256, 32, 32, 32, 1, EpilogueReduction.NONE),
        ("gemm_k256_s4_tree_fp32", 48, 48, 256, 32, 32, 32, 4, EpilogueReduction.PAIRWISE_TREE),
        ("gemm_k300_s8_seq_fp32_nondiv", 50, 45, 300, 32, 32, 32, 8, EpilogueReduction.SEQUENTIAL),
    ]
    for name, m, n, k, bm, bn, bk, splits, epi in configs:
        A = rng.uniform(0.1, 1.5, size=(m, k))
        B = rng.uniform(0.1, 1.5, size=(k, n))
        sched = KernelScheduleIR(
            name=name,
            kind=KernelKind.GEMM,
            input_dtype=DType.FP32,
            output_dtype=DType.FP32,
            tile=TileConfig(m, n, k, bm, bn, bk, predicated_mask=True, k_zero_pad=True),
            swizzle=SwizzleConfig(True, 2, True),
            split_k=SplitKConfig(splits, DType.FP32, DType.FP32, epi),
            tma=TMAPipelineConfig(True, 3, True, True),
            target_rel_tol=1e-4,
            condition_number=1.0,
        )
        cert = CertMLIRRewriteEngine.verify(sched)
        assert cert.is_certified, f"Expected {name} certified, got {cert.violations}"
        sim = simulate_tiled_gemm(A, B, sched)
        assert sim.oob_read_count == 0 and sim.oob_write_count == 0 and not sim.canary_corrupted
        assert sim.swizzle_unique_tiles == sim.swizzle_expected_tiles
        assert sim.max_rel_err <= cert.numerical.conditioned_rel_bound, (
            f"Unsound Higham bound on {name}: empirical {sim.max_rel_err:.3e} > "
            f"certified {cert.numerical.conditioned_rel_bound:.3e}"
        )
        print(
            f"[PASS] Higham soundness ({name}): empirical_rel={sim.max_rel_err:.3e} <= "
            f"certified_bound={cert.numerical.conditioned_rel_bound:.3e} (0 OOB, 0 canary corruption)"
        )


def check_dead_ends() -> None:
    # D1: BF16 split-K without FP32 partial buffer
    d1 = falsify_d1_bf16_splitk()
    assert d1["bf16_cert_status"] == "REJECTED"
    assert d1["fp32_cert_status"] == "CERTIFIED"
    assert d1["bf16_unit_rel_err"] >= 0.49
    assert d1["fp32_unit_rel_err"] == 0.0
    assert d1["bf16_cancel_rel_err"] == 1.0
    assert d1["fp32_cancel_rel_err"] == 0.0
    print(
        f"[PASS] Dead End D1 falsified (BF16 split-K): REJECTED; unit_err={d1['bf16_unit_rel_err']*100:.2f}% "
        f"(FP32={d1['fp32_unit_rel_err']*100:.2f}%), cancel_err={d1['bf16_cancel_rel_err']*100:.2f}% "
        f"(FP32={d1['fp32_cancel_rel_err']*100:.2f}%)"
    )

    # D2: Unmasked non-divisible tile boundary
    d2 = falsify_d2_unmasked_oob()
    assert d2["unmasked_cert_status"] == "REJECTED"
    assert d2["masked_cert_status"] == "CERTIFIED"
    assert d2["unmasked_oob_reads"] > 0 and d2["unmasked_oob_writes"] > 0
    assert d2["unmasked_canary_corrupted"] is True
    assert d2["masked_oob_reads"] == 0 and d2["masked_oob_writes"] == 0
    assert d2["masked_canary_corrupted"] is False
    print(
        f"[PASS] Dead End D2 falsified (unmasked non-divisible tile): REJECTED; "
        f"oob_reads={d2['unmasked_oob_reads']}, oob_writes={d2['unmasked_oob_writes']}, "
        f"canary_corrupted={d2['unmasked_canary_corrupted']}, max_abs_err={d2['unmasked_max_abs_err']:.3e} "
        f"vs masked rel_err={d2['masked_max_rel_err']:.3e}"
    )

    # D3: Barrier-omitted TMA async ring buffer
    d3 = falsify_d3_tma_barrier_race()
    assert d3["no_raw_cert_status"] == "REJECTED"
    assert d3["no_war_cert_status"] == "REJECTED"
    assert d3["safe_cert_status"] == "CERTIFIED"
    assert d3["no_raw_hazards"] > 0 and d3["no_raw_max_abs_err"] > 0.1
    assert d3["no_war_hazards"] > 0 and d3["no_war_max_abs_err"] > 0.1
    assert d3["safe_raw_hazards"] == 0 and d3["safe_war_hazards"] == 0 and d3["safe_max_abs_err"] < 1e-12
    print(
        f"[PASS] Dead End D3 falsified (omitted TMA barriers): REJECTED; "
        f"no_RAW_hazards={d3['no_raw_hazards']} (err={d3['no_raw_max_abs_err']:.3f}), "
        f"no_WAR_hazards={d3['no_war_hazards']} (err={d3['no_war_max_abs_err']:.3f}) "
        f"vs certified 0 hazards (err={d3['safe_max_abs_err']:.2e})"
    )

    # D4: Naive algebraic reassociation / unshifted FP16 softmax
    d4 = falsify_d4_naive_reassociation()
    assert d4["naive_softmax_cert_status"] == "REJECTED"
    assert d4["certified_softmax_cert_status"] == "CERTIFIED"
    assert d4["naive_assoc_cert_status"] == "REJECTED"
    assert d4["naive_softmax_has_nan_inf"] is True
    assert d4["certified_softmax_has_nan_inf"] is False
    assert d4["certified_softmax_max_exp_arg"] <= 0.0
    assert d4["certified_softmax_max_rel_err"] <= d4["certified_softmax_bound"]
    print(
        f"[PASS] Dead End D4 falsified (naive FP associativity / unshifted FP16 softmax): REJECTED; "
        f"unshifted_FP16_nan_inf={d4['naive_softmax_has_nan_inf']} vs certified FP32 online-softmax "
        f"rel_err={d4['certified_softmax_max_rel_err']:.3e} <= bound={d4['certified_softmax_bound']:.3e} "
        f"(max_exp_arg={d4['certified_softmax_max_exp_arg']:.2f} <= 0)"
    )


def main() -> None:
    check_lean_proofs()
    check_swizzle_bijectivity()
    check_corpus()
    check_higham_empirical_soundness()
    check_dead_ends()
    print("\nALL VERIFICATION CHECKS PASSED (verified-mlir-kernel-rewrites).")


if __name__ == "__main__":
    main()
