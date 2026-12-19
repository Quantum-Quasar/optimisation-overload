"""Deterministic verification suite for QuantGraph-DiskANN (efSearch vs SSD I/O Pareto).

Checks:
  1. 100M-vector RAM feasibility: QuantGraph-DiskANN fits in 25.6 GB (<=256 GB), Full-FP32 HNSW OOMs (435.2 GB)
  2. QuantGraph-DiskANN achieves >=0.90 Recall@10 SLA in <0.70 ms (>14x faster than Naive Sync DiskANN)
  3. Recall@10 per millisecond Pareto dominance: QuantGraph-DiskANN beats Naive Sync DiskANN by >14x
     and Over-Wide Beam by >1.8x among all memory-feasible high-recall (>=0.90) methods
  4. NVMe I/O round reduction: QuantGraph-DiskANN cuts I/O rounds by >18x vs Naive Sync DiskANN
  5. Rerank shortlist recall monotonicity across L_rerank in [0, 16, 32, 48, 80]
  6. Graveyard failure thresholds: No-Rerank PQ collapses <0.60 Recall@10; Naive Sync DiskANN >9 ms
  7. Pure Lean 4 Init proof verification (/home/spark/.elan/bin/lean proofs.lean: 0 sorry, 0 Mathlib, 0 axioms, >=8 theorems)
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
import time

import sim

LAB_DIR = Path(__file__).resolve().parent
PROOFS_FILE = LAB_DIR / "proofs.lean"
LEAN_BIN = Path("/home/spark/.elan/bin/lean")


def check(name: str, condition: bool, detail: str) -> bool:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}: {detail}")
    return condition


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def verify_lean_proofs() -> list[bool]:
    src = PROOFS_FILE.read_text(encoding="utf-8")
    code = _strip_lean_comments(src)
    has_mathlib = bool(re.search(r"^\s*import\s+Mathlib", code, re.MULTILINE))
    has_sorry = bool(re.search(r"\bsorry\b", code))
    has_axiom = bool(re.search(r"^\s*axiom\b", code, re.MULTILINE))
    theorem_names = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, re.MULTILINE)

    proc = subprocess.run(
        [str(LEAN_BIN), str(PROOFS_FILE)],
        capture_output=True,
        text=True,
        check=False,
    )
    lean_ok = proc.returncode == 0 and not proc.stderr.strip() and not proc.stdout.strip()

    return [
        check("lean_no_mathlib", not has_mathlib, "zero Mathlib imports"),
        check("lean_no_sorry", not has_sorry, "zero sorry tokens"),
        check("lean_no_axioms", not has_axiom, "zero custom axioms"),
        check(
            "lean_theorem_count",
            len(theorem_names) >= 8,
            f"{len(theorem_names)} formal theorems (>= 8 required)",
        ),
        check(
            "lean_typecheck",
            lean_ok,
            f"exit={proc.returncode}, stdout/stderr clean"
            if lean_ok
            else f"exit={proc.returncode}, err={proc.stderr.strip() or proc.stdout.strip()}",
        ),
    ]


def main() -> int:
    t0 = time.perf_counter()
    outcomes: list[bool] = []

    res = sim.run_benchmark_suite(seed=42)
    hnsw = res["full_fp32_hnsw"]
    pq = res["no_rerank_pq"]
    sync = res["naive_sync_diskann"]
    wide = res["overwide_beam_diskann"]
    qg = res["quantgraph_diskann"]

    # 1. 100M-vector RAM feasibility
    ram_ratio = hnsw.ram_gb_at_100m / qg.ram_gb_at_100m
    outcomes.append(
        check(
            "ram_100m_feasibility_vs_hnsw_oom",
            qg.ram_feasible_100m and not hnsw.ram_feasible_100m and ram_ratio >= 16.0,
            f"QuantGraph={qg.ram_gb_at_100m:.1f}GB (OK) vs FP32-HNSW={hnsw.ram_gb_at_100m:.1f}GB (OOM), {ram_ratio:.1f}x reduction",
        )
    )

    # 2. High-recall SLA & sub-ms latency
    speedup_vs_sync = sync.mean_latency_ms / qg.mean_latency_ms
    outcomes.append(
        check(
            "quantgraph_high_recall_and_speedup",
            qg.recall_at_10 >= 0.90 and qg.mean_latency_ms < 0.70 and speedup_vs_sync > 14.0,
            f"R@10={qg.recall_at_10:.4f} (>=0.90), Lat={qg.mean_latency_ms:.3f}ms ({speedup_vs_sync:.2f}x faster than Sync {sync.mean_latency_ms:.3f}ms)",
        )
    )

    # 3. Recall@10/ms Pareto dominance over all feasible >=0.90 recall methods
    eff_vs_sync = qg.recall_per_ms / sync.recall_per_ms
    eff_vs_wide = qg.recall_per_ms / wide.recall_per_ms
    outcomes.append(
        check(
            "pareto_recall_per_ms_dominance",
            eff_vs_sync > 14.0 and eff_vs_wide > 1.8,
            f"R@10/ms={qg.recall_per_ms:.3f} ({eff_vs_sync:.2f}x vs Sync {sync.recall_per_ms:.3f}, {eff_vs_wide:.2f}x vs Wide {wide.recall_per_ms:.3f})",
        )
    )

    # 4. NVMe I/O round reduction
    io_reduction = sync.mean_io_rounds / qg.mean_io_rounds
    outcomes.append(
        check(
            "nvme_io_round_reduction",
            qg.mean_io_rounds == 6.0 and io_reduction > 18.0,
            f"IO_rounds={qg.mean_io_rounds:.1f} vs Sync={sync.mean_io_rounds:.1f} ({io_reduction:.1f}x fewer rounds)",
        )
    )

    # 5. Rerank monotonicity sweep
    sweep = sim.run_rerank_monotonicity_sweep(seed=42)
    recalls = [m.recall_at_10 for m in sweep]
    is_mono = all(recalls[i] <= recalls[i + 1] for i in range(len(recalls) - 1))
    outcomes.append(
        check(
            "rerank_shortlist_recall_monotonicity",
            is_mono and recalls[-1] > recalls[0] + 0.35,
            f"R@10 sweep={[round(r, 4) for r in recalls]} (strictly non-decreasing)",
        )
    )

    # 6. Graveyard: No-Rerank PQ recall collapse
    outcomes.append(
        check(
            "graveyard_no_rerank_pq_recall_collapse",
            pq.recall_at_10 < 0.60 and (qg.recall_at_10 - pq.recall_at_10) > 0.35,
            f"No-Rerank PQ R@10={pq.recall_at_10:.4f} (<0.60, -{qg.recall_at_10 - pq.recall_at_10:.4f} vs QuantGraph)",
        )
    )

    # 7. Graveyard: Naive Sync DiskANN latency wall
    outcomes.append(
        check(
            "graveyard_sync_diskann_latency_wall",
            sync.mean_latency_ms > 9.0 and sync.mean_io_rounds > 100.0,
            f"Sync DiskANN Lat={sync.mean_latency_ms:.3f}ms, IO_rounds={sync.mean_io_rounds:.1f}",
        )
    )

    # 8. Lean 4 proofs
    outcomes.extend(verify_lean_proofs())

    elapsed = time.perf_counter() - t0
    passed = sum(1 for x in outcomes if x)
    total = len(outcomes)
    print(f"\nSUMMARY: {passed}/{total} checks PASSED in {elapsed:.2f}s")
    return 0 if all(outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
