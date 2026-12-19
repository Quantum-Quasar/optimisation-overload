#!/usr/bin/env python3
"""Full deterministic verification suite for CalibRRF-HybridRAG.

Checks:
  1. Pure Lean 4 Init formalization (`proofs.lean`: >= 8 theorems, zero Mathlib,
     zero sorry, zero custom axioms, zero warnings) via `/home/spark/.elan/bin/lean`.
  2. Exact WAND / HNSW early-termination pruning soundness: 100.00% top-10 match
     vs full unpruned scoring while achieving >= 20x candidate-evaluation speedup.
  3. CalibRRF-HybridRAG strictly dominates Dense-Only, BM25-Only, Uncalibrated Sum,
     Extreme RRF (k=1), and Uncalibrated RRF (k=60) on overall Recall@10, MRR@10,
     and NDCG@10 across 300 exact-ID, semantic-paraphrase, and hybrid queries.

Exits 0 on PASS, non-zero on failure.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

from sim import evaluate_all_methods


def strip_lean_comments(src: str) -> str:
    """Remove Lean 4 block (`/- ... -/`) and line (`-- ...`) comments."""
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    no_line = re.sub(r"--[^\n]*", "", no_block)
    return no_line


def verify_lean_proofs(lab_dir: Path) -> int:
    proofs_path = lab_dir / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    raw = proofs_path.read_text(encoding="utf-8")
    code = strip_lean_comments(raw)

    assert "import Mathlib" not in code, "Forbidden Mathlib import found in proofs.lean"
    assert re.search(r"\bsorry\b", code) is None, "Forbidden sorry found in proofs.lean"
    assert re.search(r"\baxiom\b", code) is None, "Forbidden custom axiom found in proofs.lean"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_]+)", code, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >= 8 theorems, found {len(theorems)}"

    lean_bin = Path(os.environ.get("HOME", "/home/spark")) / ".elan" / "bin" / "lean"
    if not lean_bin.exists():
        lean_bin = Path("/home/spark/.elan/bin/lean")
    assert lean_bin.exists(), f"Lean binary not found at {lean_bin}"

    proc = subprocess.run(
        [str(lean_bin), str(proofs_path)],
        cwd=str(lab_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Lean verification failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    )
    assert proc.stdout.strip() == "" and proc.stderr.strip() == "", (
        f"Unexpected Lean warnings/output:\n{proc.stdout}\n{proc.stderr}"
    )
    return len(theorems)


def verify_retrieval_benchmark() -> dict:
    res = evaluate_all_methods(seed=42, top_k=10)
    s = res["summary"]

    # 1. Exact WAND soundness & pruning speedup
    assert res["wand_exact_match_pct"] == 100.0, (
        f"Expected 100.0% WAND exact match, got {res['wand_exact_match_pct']:.2f}%"
    )
    calib = s["calib_rrf_wand"]
    assert calib["pruning_speedup_x"] >= 20.0, (
        f"Expected >= 20x pruning speedup, got {calib['pruning_speedup_x']:.2f}x"
    )

    # 2. CalibRRF-HybridRAG strictly beats every baseline on Recall@10, MRR@10, and NDCG@10
    for baseline in ["dense_only", "bm25_only", "uncalib_sum", "rrf_k1_extreme", "uncalib_rrf_k60"]:
        b = s[baseline]
        assert calib["recall_at_10"] > b["recall_at_10"], (
            f"calib R@10 ({calib['recall_at_10']:.4f}) did not beat {baseline} ({b['recall_at_10']:.4f})"
        )
        assert calib["mrr_at_10"] > b["mrr_at_10"], (
            f"calib MRR@10 ({calib['mrr_at_10']:.4f}) did not beat {baseline} ({b['mrr_at_10']:.4f})"
        )
        assert calib["ndcg_at_10"] > b["ndcg_at_10"], (
            f"calib NDCG@10 ({calib['ndcg_at_10']:.4f}) did not beat {baseline} ({b['ndcg_at_10']:.4f})"
        )

    # 3. Graveyard failure modes verified
    assert s["dense_only"]["exact_id_recall"] < 0.20
    assert s["bm25_only"]["semantic_recall"] < 0.05
    assert s["uncalib_sum"]["semantic_recall"] < 0.05
    assert s["rrf_k1_extreme"]["hybrid_ndcg"] < 0.55

    return res


def main() -> int:
    t0 = time.perf_counter()
    lab_dir = Path(__file__).resolve().parent

    n_theorems = verify_lean_proofs(lab_dir)
    res = verify_retrieval_benchmark()
    dt = time.perf_counter() - t0

    s = res["summary"]
    c = s["calib_rrf_wand"]
    r60 = s["uncalib_rrf_k60"]
    d = s["dense_only"]
    b = s["bm25_only"]
    u = s["uncalib_sum"]

    print(f"[PASS] Lean 4 proofs verified: {n_theorems} Init-only theorems (0 warnings, 0 sorry, 0 axioms)")
    print(
        f"[PASS] CalibRRF-HybridRAG: R@10={c['recall_at_10']:.4f}, MRR@10={c['mrr_at_10']:.4f}, "
        f"NDCG@10={c['ndcg_at_10']:.4f} | WAND exact={res['wand_exact_match_pct']:.2f}% "
        f"({c['pruning_speedup_x']:.1f}x speedup, {c['avg_docs_evaluated']:.1f}/{res['num_docs']} docs)"
    )
    print(
        f"[PASS] Baselines beaten: UncalibRRF-k60 (R@10={r60['recall_at_10']:.4f}, NDCG={r60['ndcg_at_10']:.4f}), "
        f"Dense-Only (R@10={d['recall_at_10']:.4f}, ExactID={d['exact_id_recall']:.3f}), "
        f"BM25-Only (R@10={b['recall_at_10']:.4f}, Sem={b['semantic_recall']:.3f}), "
        f"UncalibSum (R@10={u['recall_at_10']:.4f}, Sem={u['semantic_recall']:.3f})"
    )
    print(f"[PASS] All CalibRRF-HybridRAG checks passed in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
