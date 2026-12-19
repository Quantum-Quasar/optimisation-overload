# Calibrated Hybrid BM25 + Dense Retrieval Fusion (`CalibRRF-HybridRAG`)

Formal Lean 4 verification and deterministic retrieval simulation of **Calibrated Reciprocal Rank Fusion (`k* = 15`) + Median-Anchored Convex Score Calibration + Sound WAND/HNSW Early-Termination Pruning**, benchmarked against `Dense-Only`, `BM25-Only`, `Uncalibrated Sum`, `Extreme RRF (k=1)`, and `Uncalibrated RRF (k=60)` across 300 exact-identifier, semantic-paraphrase, and hybrid queries over a 4,000-document corpus.

## Architecture Summary
1. **Calibrated Hybrid Fusion (`k* = 15` + Convex Score Calibration)**:
   - Combines normalized RRF (`k* = 15`, weight `0.72`) with median-anchored min-max convex score fusion (`0.45 * BM25_norm + 0.55 * Dense_norm`, weight `0.28`), preserving both consensus rank stability (suppressing single-modality decoys) and sharp top-rank score discrimination.
2. **Sound WAND / HNSW Early-Termination Pruning**:
   - Seeds the candidate union from top-$M$ (`M = 64`) BM25 postings and Dense HNSW entries, establishes the $K$-th best threshold $\theta_K$, and skips every remaining corpus block whose tight upper bound satisfies $U_B + U_D < \theta_K$ (formally proved lossless in Theorem 7).
   - Achieves **100.00% exact top-10 match** vs full corpus scoring while cutting evaluated documents by **`32.4x`** (`123.5` vs `4,000.0` docs/query).

## Lean 4 Formal Theorem Inventory (`proofs.lean`)
9 pure Lean 4 `Init` theorems (**zero** `import Mathlib`, **zero** `sorry`, **zero** custom `axiom`s):

| # | Theorem | Formal Guarantee |
|---|---|---|
| 1 | `rrf_strict_monotonicity_in_rank` | RRF is strictly decreasing in rank for both single-modality and two-modality fusion (`k >= 1`). |
| 2 | `rrf_bounded_score_range` | Two-modality RRF is strictly positive and bounded above by `2 / (k + 1)`. |
| 3 | `rrf_rank_inversion_stability` | For all `k >= 1` and `L >= 6`, dual-modality consensus `(2, 2)` strictly beats single-modality outlier `(1, L)`. |
| 4 | `top_k_recall_union_lower_bound` | Hybrid candidate union recall `hB + hD - hBD >= max(hB, hD)`, with strict gain whenever modalities find complementary docs. |
| 5 | `uncalibrated_sum_scale_domination_cliff` | Under raw sum `s_B + s_D`, a BM25 gap `>= 2` overrides any dense cosine advantage `<= 1`. |
| 6 | `convex_minmax_calibration_bounds` | Min-max calibrated convex fusion `w * b_norm + (W - w) * d_norm` is strictly bounded in `[0, W * S]`. |
| 7 | `wand_early_termination_soundness` | If `U_B + U_D < theta_K`, pruning the document/block is strictly lossless for exact top-$K$ retrieval. |
| 8 | `wand_pruning_latency_speedup_bound` | Evaluating `m` of `N` docs (`m * r <= N`) guarantees `>= r`-fold scoring speedup. |
| 9 | `calibrated_k_star_beats_unsmoothed_k0` | At `k = 0`, outlier `(1, 100)` beats consensus `(2, 2)`; at calibrated `k* = 15`, `(2, 2)` strictly beats `(1, 100)`. |

## Verified Benchmark Metrics (`sim.py`, `N = 4,000` docs, `Q = 300` queries, seed `42`)

| Method | Recall@10 | MRR@10 | NDCG@10 | Exact-ID R@10 | Semantic R@10 | Hybrid NDCG@10 | Eval Docs (Speedup) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `dense_only` | `0.6933` | `0.4132` | `0.5389` | `0.080` | `1.000` | `0.574` | `4000.0` (`1.0x`) |
| `bm25_only` | `0.6593` | `0.4000` | `0.5197` | `1.000` | `0.000` | `0.559` | `4000.0` (`1.0x`) |
| `uncalib_sum` | `0.6620` | `0.4000` | `0.5213` | `1.000` | `0.000` | `0.564` | `4000.0` (`1.0x`) |
| `rrf_k1_extreme` | `0.9280` | `0.6414` | `0.6926` | `0.998` | `1.000` | `0.451` | `4000.0` (`1.0x`) |
| `uncalib_rrf_k60` | `0.9640` | `0.9683` | `0.9248` | `0.892` | `1.000` | `1.000` | `4000.0` (`1.0x`) |
| **`calib_rrf_wand`** | **`1.0000`** | **`0.9811`** | **`0.9428`** | **`1.000`** | **`1.000`** | **`1.000`** | **`123.5` (`32.4x`)** |

- **WAND/HNSW Early-Termination Exact Top-10 Match vs Full Scan**: **`100.00%`** (`300/300` queries).

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
