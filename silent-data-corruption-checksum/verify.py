#!/usr/bin/env python3
"""Deterministic verification script for silent-data-corruption-checksum."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from cluster_sim import run_benchmark_suite  # noqa: E402
from guards import gemm_abft_flop_overhead  # noqa: E402


def find_lean() -> str | None:
    cand = Path.home() / ".elan" / "bin" / "lean"
    if cand.exists():
        return str(cand)
    return shutil.which("lean")


def main() -> int:
    t0 = time.perf_counter()
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        status = "PASS" if cond else "FAIL"
        print(f"[{status}] {msg}")
        if not cond:
            failures.append(msg)

    res = run_benchmark_suite(seed=42)

    # 1. Exact FP64 ABFT identity w^T (A B) = (w^T A) B
    fp64_err = float(res["fp64_exact_abft_err"])
    check(fp64_err < 1e-11, f"Exact FP64 ABFT identity ||w^T(AB) - (w^TA)B||_inf = {fp64_err:.3e} < 1e-11")

    # 2. FLOP overhead < 0.5% at 4096^3 vs DMR 100%
    ov_4096 = gemm_abft_flop_overhead(4096, 4096, 4096, num_vectors=3) * 100.0
    check(ov_4096 < 0.5, f"RandWeight-ABFT (r=3) FLOP overhead at 4096^3 = {ov_4096:.3f}% < 0.5% (vs DMR 100%)")

    # 3. FP8 & BF16 GEMM detection & 0% clean FPR
    for label, key in (("FP8 E4M3", "fp8_gemm"), ("BF16", "bf16_gemm")):
        g = res[key]
        rw_tprs = [g[m]["randweight_abft"].detection_rate for m in g]
        rw_fpr = g["single_bitflip_exp"]["randweight_abft"].false_positive_rate
        mean_tpr = sum(rw_tprs) / len(rw_tprs)
        naive_cancel = g["paired_cancellation"]["naive_unweighted"].detection_rate
        static_fpr = g["single_bitflip_exp"]["static_tight_abft"].false_positive_rate
        check(
            rw_fpr == 0.0 and mean_tpr >= 0.995,
            f"{label} GEMM RandWeight-ABFT: mean TPR={mean_tpr*100:.2f}% (>=99.5%), clean FPR={rw_fpr*100:.2f}%",
        )
        check(
            naive_cancel == 0.0,
            f"Graveyard [{label} Naive Unweighted Cancellation Blind Spot]: TPR={naive_cancel*100:.2f}%",
        )
        check(
            static_fpr > 0.50,
            f"Graveyard [{label} Static Tight Threshold False Positives]: clean FPR={static_fpr*100:.1f}% > 50%",
        )

    # 4. BF16 Attention SDC detection
    attn = res["bf16_attention"]
    check(
        attn["clean_fpr"] == 0.0
        and attn["bitflip_tpr"] == 1.0
        and attn["cancellation_tpr"] == 1.0
        and attn["naive_cancellation_tpr"] == 0.0,
        (
            f"BF16 Attention: RandWeight FPR={attn['clean_fpr']*100:.1f}%, bitflip TPR={attn['bitflip_tpr']*100:.1f}%, "
            f"cancel TPR={attn['cancellation_tpr']*100:.1f}% (vs Naive cancel TPR={attn['naive_cancellation_tpr']*100:.1f}%)"
        ),
    )

    # 5. 10K-100K GPU cluster goodput & DMR 100% FLOP tax Graveyard
    c10k = res["cluster_10k"]
    c100k = res["cluster_100k"]
    check(
        c10k["randweight_abft"].effective_goodput_pct > 99.0
        and c100k["randweight_abft"].effective_goodput_pct > 99.0
        and c100k["dmr"].effective_goodput_pct <= 50.1
        and c100k["unprotected"].effective_goodput_pct < 1.0,
        (
            f"Cluster goodput (10K / 100K GPUs): RandWeight={c10k['randweight_abft'].effective_goodput_pct:.2f}% / "
            f"{c100k['randweight_abft'].effective_goodput_pct:.2f}% vs DMR={c100k['dmr'].effective_goodput_pct:.2f}%, "
            f"Unprotected={c10k['unprotected'].effective_goodput_pct:.1f}% / {c100k['unprotected'].effective_goodput_pct:.1f}%"
        ),
    )

    # 6. Canonical claim.json v1 validation
    claim_path = HERE / "claim.json"
    claim_data = json.loads(claim_path.read_text())
    not_prom = [c for c in claim_data.get("claims", []) if c.get("verdict") == "NOT_PROMISING"]
    check(
        claim_data.get("schema_version") == "1.0"
        and claim_data.get("lab") == "silent-data-corruption-checksum"
        and len(claim_data.get("claims", [])) >= 6
        and len(not_prom) >= 3,
        f"Canonical claim.json v1 valid ({len(claim_data.get('claims', []))} claims, {len(not_prom)} NOT_PROMISING)",
    )

    # 7. Lean 4 pure Init proofs check
    lean_bin = find_lean()
    proofs_path = HERE / "proofs.lean"
    check(lean_bin is not None and proofs_path.exists(), f"Lean 4 binary & proofs.lean present ({lean_bin})")
    if lean_bin and proofs_path.exists():
        raw = proofs_path.read_text()
        txt = re.sub(r"/-.*?-/", "", raw, flags=re.S)
        txt = re.sub(r"--.*", "", txt)
        has_sorry = bool(re.search(r"\bsorry\b", txt))
        has_mathlib = bool(re.search(r"\bimport\s+Mathlib\b", txt))
        has_axiom = bool(re.search(r"\baxiom\b", txt))
        thm_count = len(re.findall(r"\btheorem\s+", txt))
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, timeout=60)
        check(
            proc.returncode == 0 and not has_sorry and not has_mathlib and not has_axiom and thm_count >= 6,
            f"Lean 4 proofs ({thm_count} theorems): rc={proc.returncode}, sorry={has_sorry}, mathlib={has_mathlib}, axiom={has_axiom}",
        )

    elapsed = time.perf_counter() - t0
    check(elapsed < 20.0, f"Runtime budget <20s satisfied ({elapsed:.2f}s)")
    print(f"\nElapsed: {elapsed:.2f}s | Failures: {len(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
