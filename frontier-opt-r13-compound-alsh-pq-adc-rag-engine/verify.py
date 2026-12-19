#!/usr/bin/env python3
"""
Standalone verification script for Round 13:
Compounded ALSH MIPS + FAISS PQ-ADC LUT Scan + Xor-Filter Sublinear RAG Retrieval Engine.
Exits 0 iff all formal invariants, accuracy gates, and ablation monotonicity checks pass.
"""

from __future__ import annotations

import sys
from sim import (
    AblationRow,
    benchmark_unequal_norm_mips_stress,
    run_full_benchmark,
)


def main() -> int:
    rep = run_full_benchmark(seed=42)
    stress = benchmark_unequal_norm_mips_stress(seed=77)
    ablations = rep["ablations"]
    assert isinstance(ablations, list) and len(ablations) == 4
    brute, alsh, pq, comp = ablations
    assert all(isinstance(r, AblationRow) for r in ablations)

    checks = [
        ("Xor-Filter zero false negatives (0/200)", rep["xor_fn"] == 0),
        ("Xor-Filter false-positive rate < 0.1% on 10k negatives", rep["xor_fp_10k"] < 10),
        ("Xor-Filter rejects >= 99% of negative tenant queries", rep["neg_rejected"] >= int(0.99 * rep["neg_total"])),
        ("ALSH inner-product preservation error < 1e-12", rep["alsh_max_dot_err"] < 1e-12),
        ("PQ-ADC LUT-vs-decoded exactness error < 1e-12 (FP64)", rep["pq_lut_max_err"] < 1e-12),
        ("PQ memory compression exact 32.0x (10.24 MB -> 0.32 MB)", abs(comp.mem_compression - 32.0) < 1e-9),
        ("Compounded Recall@10 >= 0.90 on positive MIPS queries", comp.recall_at_10 >= 0.90),
        ("Compounded FLOP/op collapse >= 20x vs brute-force", comp.op_collapse_vs_brute >= 20.0),
        ("Ablation monotonicity: Compounded ops < ALSH-only and < PQ-only", comp.avg_ops_per_query < alsh.avg_ops_per_query and comp.avg_ops_per_query < pq.avg_ops_per_query),
        ("Ablation monotonicity: ALSH-only and PQ-only ops < Brute-Force", alsh.avg_ops_per_query < brute.avg_ops_per_query and pq.avg_ops_per_query < brute.avg_ops_per_query),
        ("Unequal-norm MIPS stress: ALSH beats Naive Cosine SimHash recall", stress["alsh_cosine_recall10"] >= 0.80 and stress["naive_simhash_cosine_recall10"] <= 0.10),
        ("Unequal-norm MIPS stress: ALSH rejects low-norm distractors", stress["alsh_distractors"] < 25 and stress["naive_simhash_distractors"] >= 400),
    ]

    failed = 0
    for name, ok in checks:
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}")
        if not ok:
            failed += 1

    print(
        f"\nSummary: {len(checks) - failed}/{len(checks)} checks passed | "
        f"Compounded OpSave={comp.op_collapse_vs_brute:.1f}x, "
        f"WallSpd={comp.wall_speedup_vs_brute:.2f}x, "
        f"Recall@10={comp.recall_at_10:.4f}, "
        f"MemComp={comp.mem_compression:.1f}x"
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
