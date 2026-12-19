# Ledger: Upper-Triangular Causal-Mask Block Skipping & Dynamic SM Load Balancing
- **Directory:** `causal-mask-skip-triangle-tile/`
- **Audit Section(s):** `Wave 64 — Upper-Triangular Causal-Mask Block Skipping & Dynamic SM Load Balancing`
- **Verification Contract:** `python3 causal-mask-skip-triangle-tile/verify.py` (`PASS`), `/usr/bin/lean causal-mask-skip-triangle-tile/proofs.lean` (`PASS`), `pytest -q causal-mask-skip-triangle-tile/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 64 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Symmetric-Pair-Folding-CausalSkip`** | `[PROMISING]` | Eliminates `49.8%–49.98%` FLOPs; `>= 1.90x–2.25x` speedup over dense, `> 1.50x` over D2, `> 1.12x` over D3; exact `1.00x` SM balance when $2S \mid T$. | Exact (`< 1e-13` FP64) | Best for uniform sequence lengths in prefill / training |
| **`LPT-Diagonal-Aware-WorkSteal-Sched`** | `[PROMISING]` | `<= 1.02x` SM imbalance on $T \ge 1024$, `>= 1.90x` speedup over dense, and `< 1.15x` imbalance on ragged variable-length batches. | Exact (`< 1e-13` FP64) | Ideal for ragged continuous-batching prefill and non-divisible $T / 2S$ |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving exact `T+1` pair folding, `> 49.97%` FLOP savings, and `> 1.9x` last-row imbalance. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Dense-Compute-Then-Mask`** | `[NOT PROMISING]` | Computes all $T^2$ tiles, wasting `49.8%–49.98%` of FLOPs on $-\infty$-masked upper tiles. | Exact baseline | Leaves half of TensorCore throughput unused |
| **Dead End D2: `Contiguous-Row-Block-CausalSkip`** | `[NOT PROMISING]` | `>= 1.85x–1.95x` SM load imbalance erases the `2x` causal-skip FLOP savings (`~1.1x–1.2x` speedup). | Exact | Tail SMs receive nearly $2\times$ average tile work |
| **Dead End D3: `Uniform-Mask-On-Lower-Tiles`** | `[NOT PROMISING]` | Runs element-wise causal predicates on `> 99.8%` strictly lower unmasked tiles (`> 12%` throughput loss vs Alg 1). | Exact | Missing diagonal-vs-lower loop specialization |

## Reusable Verified Primitives (For Other Problems)
- **`eval_symmetric_pair_folding` & `eval_lpt_diagonal_worksteal`** (`causal-mask-skip-triangle-tile/simulator.py`): SM load-balancing schedulers for triangular and ragged causal attention grids.
- **Lean 4.36.0 Triangular Tile Theorems (`causal-mask-skip-triangle-tile/proofs.lean`)**: 10 zero-dependency theorems (`gauss_active_causal_tiles`, `symmetric_pair_folding_constant_work`, `pair_folding_exact_balance_total`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D1 — Compute all $T^2$ QK/PV tiles densely and apply the causal $-\infty$ mask post-hoc.
  - **`breaks_at`:** Wastes $\frac{T(T-1)}{2}$ upper-triangular tiles (`49.95%` at $T=1024$, `49.98%` at $T=2048$) on values that zero out after softmax.
  - **`salvage`:** Dense inner-loop kernel with zero masking is optimal for strictly lower tiles ($j < i$).
  - **`closeness`:** Terminate the KV tile loop at $j = i$ (`Symmetric-Pair-Folding-CausalSkip`).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Dead End D2 — Skip upper-triangular tiles ($j > i$) while assigning contiguous row chunks to SMs.
  - **`breaks_at`:** Because row $i$ has $i + 1$ active tiles, the last SM receives `>= 1.85x–1.95x` the mean SM workload, collapsing end-to-end speedup from `~2.1x` down to `~1.15x`.
  - **`salvage`:** Exact same `50%` FLOP reduction still holds; only the CTA-to-SM mapping is broken.
  - **`closeness`:** Fold complementary rows $(i, T - 1 - i)$ onto the same SM (`Symmetric-Pair-Folding-CausalSkip`) or dispatch in LPT order (`LPT-Diagonal-Aware-WorkSteal-Sched`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D3 — Skip upper-triangular tiles and fold rows, but keep the element-wise causal mask check (`col > row`) inside the inner loop for all tiles $j \le i$.
  - **`breaks_at`:** Over `99.8%` of active tiles at $T = 1024$ are strictly lower-triangular ($j < i$) and require zero masking; uniform masking forfeits `> 12%` throughput.
  - **`salvage`:** Diagonal-tile masking is still required for the $T$ tiles with $j = i$.
  - **`closeness`:** Peel off the $j = i$ diagonal tile and run a mask-free fast path for all $j < i$.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `LPT-Diagonal-Aware-WorkSteal-Sched` to packed multi-document block-diagonal causal masks with document-boundary split tiles.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 64 (Causal-Mask Triangle Tile Skipping):** `[Empirical Note — Promising]` `Symmetric-Pair-Folding-CausalSkip` and `LPT-Diagonal-Aware-WorkSteal-Sched` eliminate `49.8%–49.98%` wasted FLOPs, achieve `>= 1.90x–2.25x` speedup over dense with `<= 1.02x` SM imbalance (`T >= 1024`), preserve `< 1e-13` FP64 parity, and ship `10` Lean 4.36.0 proofs (`causal-mask-skip-triangle-tile/`).
- **Wave 64:** `[Empirical Note — Not Promising / Falsified]` Dense compute-then-mask (`~50%` wasted FLOPs), contiguous row-chunk SM assignment (`>= 1.85x` imbalance), and uniform masking on strictly lower tiles (`> 12%` throughput loss) are falsified (`causal-mask-skip-triangle-tile/`).
