#!/usr/bin/env python3
"""Deterministic verification contract for `lora-multi-tenant-serving`.

Runs in <25s on CPU, exits 0 on PASS:
  1. Checks Lean 4 machine-checked proofs (`lean lora-multi-tenant-serving/proofs.lean`) with 0 sorry.
  2. Runs full `pytest` unit & parity suite.
  3. Runs deterministic `Exact-SGMV-Ref` FP64 (<1e-13) parity & +-12 sigma outlier verification.
  4. Runs deterministic H100/B200 multi-tenant LoRA benchmarks & all 4 adversarial falsification gates.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, LAB_DIR)

from benchmarks import run_all_benchmarks


def check_lean_proofs() -> None:
    proofs_path = os.path.join(LAB_DIR, "proofs.lean")
    with open(proofs_path, "r", encoding="utf-8") as f:
        src = f.read()
    # Check code lines (excluding comments) for sorry or axiom
    for idx, line in enumerate(src.splitlines(), start=1):
        code = line.split("--", 1)[0]
        if "sorry" in code.split() or code.lstrip().startswith("axiom "):
            raise AssertionError(f"Forbidden sorry/axiom at proofs.lean:{idx}: {line}")

    lean_bin = shutil.which("lean")
    if lean_bin is None:
        raise RuntimeError("lean binary not found on PATH")
    proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}")
    print("[PASS] Lean 4 proofs compiled cleanly (0 sorry, 0 custom axioms)")


def check_pytest() -> None:
    tests_dir = os.path.join(LAB_DIR, "tests")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", tests_dir],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"pytest failed:\n{proc.stdout}\n{proc.stderr}")
    summary = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "ok"
    print(f"[PASS] pytest suite: {summary}")


def main() -> int:
    t0 = time.perf_counter()

    check_lean_proofs()
    check_pytest()

    out_json = os.path.join(LAB_DIR, "results", "benchmark_summary.json")
    res = run_all_benchmarks(save_path=out_json)

    # Gate 1: Exact-SGMV-Ref FP64 < 1e-13 parity
    p = res["exact_sgmv_parity"]
    assert p["fp64_max_abs_err_sgmv_vs_merged"] < 1e-13, p
    assert p["fp64_max_abs_err_sgmv_vs_unmerged"] < 1e-13, p
    assert p["fp64_adversarial_12sigma_max_abs_err"] < 1e-13, p
    print(
        f"[PASS] Exact-SGMV-Ref FP64 parity: vs_merged={p['fp64_max_abs_err_sgmv_vs_merged']:.3e}, "
        f"12sigma={p['fp64_adversarial_12sigma_max_abs_err']:.3e} (<1e-13)"
    )

    # Gate 2: Falsification #1 — Weight-merged static OOM at A >= 2 on 70B
    oom = res["hbm_oom_analysis"]
    assert oom["H100_Llama-3-70B_FP8"]["oom_at_A"] == 2
    assert oom["B200_Llama-3-70B_BF16"]["oom_at_A"] == 2
    print(
        f"[PASS] Falsification #1 (Merged OOM): H100 70B-FP8 & B200 70B-BF16 OOM at A>=2 "
        f"(H100 8B-BF16 OOM at A>={oom['H100_Llama-3-8B_BF16']['oom_at_A']})"
    )

    # Gate 3: Falsification #2 — Uniform r_max=64 zero-padding waste 3x-8x
    pad = res["padding_waste_analysis"]
    assert pad["pure_r8_padded_to_r64_waste_x"] == 8.0
    assert pad["mixed_uniform_dist_waste_x"] > 3.0
    assert pad["zipf_s_1.2_waste_x"] > 3.5
    print(
        f"[PASS] Falsification #2 (Uniform Padding): 8.0x on r=8, "
        f"{pad['mixed_uniform_dist_waste_x']:.2f}x uniform mixed, {pad['zipf_s_1.2_waste_x']:.2f}x Zipf(1.2)"
    )

    # Gate 4: Novel Algorithm 1 (`RankCoalesce-LoRA` + `CSF-Pin`) throughput & hit-rate dominance
    h100_1000_12 = next(
        r for r in res["h100_llama8b_sweep"] if r["A"] == 1000 and r["zipf_s"] == 1.2
    )["policies"]
    b200_1000_12 = next(
        r for r in res["b200_llama70b_sweep"] if r["A"] == 1000 and r["zipf_s"] == 1.2
    )["policies"]
    sp_h100 = h100_1000_12["rank_coalesce_lora"]["throughput_tok_s"] / h100_1000_12["slora_unified"]["throughput_tok_s"]
    sp_b200 = b200_1000_12["rank_coalesce_lora"]["throughput_tok_s"] / b200_1000_12["slora_unified"]["throughput_tok_s"]
    assert sp_h100 > 1.50, f"Expected >1.50x on H100, got {sp_h100:.2f}x"
    assert sp_b200 > 1.50, f"Expected >1.50x on B200, got {sp_b200:.2f}x"
    print(
        f"[PASS] RankCoalesce-LoRA + CSF-Pin (A=1000, s=1.2): "
        f"H100 8B {sp_h100:.2f}x vs S-LoRA ({h100_1000_12['rank_coalesce_lora']['throughput_tok_s']:.1f} tok/s), "
        f"B200 70B {sp_b200:.2f}x vs S-LoRA ({b200_1000_12['rank_coalesce_lora']['throughput_tok_s']:.1f} tok/s)"
    )

    # Gate 5: Falsification #3 — Unbounded affinity starvation under flat s=0.0, A=1000
    unb = res["falsification_unbounded_affinity"]
    assert unb["unbounded_affinity"]["p99_ttft_ms"] > 2000.0
    assert unb["rank_coalesce_lora_bounded"]["slo_attainment_pct"] == 100.0
    print(
        f"[PASS] Falsification #3 (Unbounded Affinity): p99={unb['unbounded_affinity']['p99_ttft_ms']:.1f}ms "
        f"({unb['p99_ttft_blowup_x']:.1f}x blowup) vs bounded RankCoalesce p99="
        f"{unb['rank_coalesce_lora_bounded']['p99_ttft_ms']:.1f}ms (100.0% SLO)"
    )

    # Gate 6: Falsification #4 — Belady cyclic LRU thrashing vs. CSF-Pin
    lru = res["falsification_lru_thrashing_h100_8b"]
    assert lru["lru_hit_rate"] == 0.0
    assert abs(lru["csf_pin_hit_rate"] - 16.0 / 17.0) < 1e-9
    print(
        f"[PASS] Falsification #4 (Belady LRU Thrashing): LRU hit=0.0% vs CSF-Pin hit="
        f"{lru['csf_pin_hit_rate']*100:.2f}% ({lru['swap_stall_reduction_x']:.1f}x fewer PCIe swaps)"
    )

    elapsed = time.perf_counter() - t0
    assert elapsed < 25.0, f"verify.py exceeded 25s budget: {elapsed:.2f}s"
    print(f"\nALL VERIFICATION GATES PASSED in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
