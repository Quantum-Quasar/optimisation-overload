# Ledger: Exact Memory-Bubble Trade-off across GPipe, 1F1B, and v-Chunk Interleaved 1F1B
- **Directory:** `pipeline-1f1b-interleaved-mem/`
- **Audit Section(s):** `Wave 67 — Exact Memory-Bubble Trade-off across GPipe, 1F1B, and v-Chunk Interleaved 1F1B`
- **Verification Contract:** `python3 pipeline-1f1b-interleaved-mem/verify.py` (`PASS`), `/usr/bin/lean pipeline-1f1b-interleaved-mem/proofs.lean` (`PASS`), `pytest -q pipeline-1f1b-interleaved-mem/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 67 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`DP-Balanced-1F1B`** | `[PROMISING]` | Cuts peak activation memory by `>= 2.0x` below GPipe (`O(P)` vs `O(M)`) while minimizing stage bottleneck load with `< 1e-13` FP64 grad parity. | Exact (`< 1e-13` FP64) | Leaves $(P-1)/(M+P-1)$ pipeline bubble unreduced ($v=1$) |
| **`Hetero-DP-Interleaved-1F1B`** | `[PROMISING]` | Strictly beats `DP-Balanced-1F1B` on bubble & makespan, beats naive uniform Interleaved (D2) by `>= 1.18x`, avoids P2P comm wall (D3), and cuts memory `>= 2.0x` vs GPipe (D1). | Exact (`< 1e-13` FP64) | Optimal at $v \in \{2, 4\}$ where bubble savings outweigh $2M(vP-1)$ P2P handoffs |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving GPipe vs 1F1B memory bound, $v$-chunk bubble cut, heterogeneous makespan lower bound, and P2P scaling. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `GPipe-AllForward-AllBackward`** | `[NOT PROMISING]` | Holds all $M$ microbatch activations concurrently (`>= 2.0x–4.0x` higher peak activation memory). | Exact baseline | OOMs at large $M$ required to amortize pipeline bubbles |
| **Dead End D2: `Naive-Uniform-Interleaved-Hetero`** | `[NOT PROMISING]` | Uniform layer counts overload embedding/LM-head/straggler stages (`>= 1.18x` slower makespan). | Exact | Bottleneck stage dictates steady-state throughput regardless of $v$ |
| **Dead End D3: `OverChunked-Interleaved-CommWall`** | `[NOT PROMISING]` | Excessive virtual chunking ($v=8$) quadruples P2P boundaries (`31` vs `7` at $P=4$) and degrades makespan. | Exact | Small-message P2P latency exceeds diminishing bubble reduction |

## Reusable Verified Primitives (For Other Problems)
- **`dp_optimal_partition` & `simulate_pipeline_schedule`** (`pipeline-1f1b-interleaved-mem/simulator.py`): Exact painter's-partition DP load balancer and DAG-verified discrete-event pipeline simulator for GPipe, 1F1B, and $v$-chunk Interleaved 1F1B.
- **Lean 4.36.0 Pipeline Scheduling Theorems (`pipeline-1f1b-interleaved-mem/proofs.lean`)**: 10 zero-dependency theorems (`one_f_one_b_strictly_beats_gpipe_mem`, `interleaved_v_cuts_bubble_denominator`, `hetero_dp_balancing_cuts_makespan_lb`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Run GPipe all-forward then all-backward across $M = 16–32$ microbatches.
  - **`breaks_at`:** Peak activation memory scales as $O(M)$, inflating HBM activation footprint by `>= 2.0x–4.0x` over 1F1B/Interleaved.
  - **`salvage`:** Identical exact FP64 microbatch gradient accumulation.
  - **`closeness`:** Switch to 1F1B or $v$-chunk Interleaved 1F1B to bound peak activations to $O(P)$.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D2 — Apply $v$-chunk Interleaved 1F1B with uniform layer counts per chunk on heterogeneous layers (heavy embedding/LM-head).
  - **`breaks_at`:** Bottleneck stage load $t_{\max}$ stays $1.4–1.8\times$ above average, inflating makespan by `>= 1.18x` even with interleaving.
  - **`salvage`:** Interleaved 1F1B schedule remains optimal once chunks are load-balanced.
  - **`closeness`:** Pre-partition layers with exact DP painter's partitioning (`Hetero-DP-Interleaved-1F1B`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D3 — Push virtual chunk count to $v = 8$ to eliminate the last few percent of pipeline bubble.
  - **`breaks_at`:** P2P boundaries grow to $2M(vP - 1)$ (`> 4x` more handoffs than $v=2$), causing P2P overhead to exceed saved bubble time.
  - **`salvage`:** Moderate interleaving ($v \in \{2, 4\}$) captures most of the bubble reduction cheaply.
  - **`closeness`:** Cap $v$ where marginal bubble savings still exceed marginal P2P handoff cost.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Combine `Hetero-DP-Interleaved-1F1B` with DualPipe/ZB-V backward-weight splitting ($B_x / B_w$) to drive residual heterogeneous bubble below `1%`.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 67 (Pipeline 1F1B & Interleaved Heterogeneous Trade-off):** `[Empirical Note — Promising]` `DP-Balanced-1F1B` and `Hetero-DP-Interleaved-1F1B` cut peak activation memory `>= 2.0x` vs GPipe and beat naive uniform Interleaved 1F1B by `>= 1.18x` under heterogeneous stages with `< 1e-13` grad parity and `10` Lean 4.36.0 proofs (`pipeline-1f1b-interleaved-mem/`).
- **Wave 67:** `[Empirical Note — Not Promising / Falsified]` GPipe $O(M)$ activation memory (`>= 2.0x` bloat), naive uniform partitioning on heterogeneous layers (`>= 1.18x` slower), and over-chunked $v=8$ P2P comm wall are falsified (`pipeline-1f1b-interleaved-mem/`).
