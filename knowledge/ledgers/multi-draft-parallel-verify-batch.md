# Ledger: Batched Heterogeneous-Draft Speculative Verification
- **Directory:** `multi-draft-parallel-verify-batch/`
- **Audit Section(s):** `Sec 6.2`
- **Verification Contract:** `python3 multi-draft-parallel-verify-batch/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `Dynamic-MarginalYield-Waterfill` | `[PROMISING]` | `3,479.9 tok/s` (`2.07x` > NoSpec, `2.45x` > Serialized, `+14.0%` > Uniform-MaxK), `37.8%` waste vs `61.4%` | Yes (`TVD = 5.6e-17`) | Concave water-filling on $\alpha_i^{k_i+1}$ maximizes expected tokens per shared target pass within $M_{\text{ridge}}$ |
| `Ragged-HeteroK-RidgePacked-Verify` | `[PROMISING]` | `3,437.1 tok/s` (`2.05x` > NoSpec, `+12.6%` > Uniform-MaxK), `19.75 ms/step`, `34.7%` waste | Yes (`TVD = 5.6e-17`) | Closed-form $k_i^* \in \{6,3,1\}$ ragged-packed with zero padding into one shared target pass |
| `Uniform-MaxK-Padded-Verify` | `[NOT PROMISING]` | `3,053.0 tok/s`, `61.4%` wasted verify tokens, `24.27 ms/step` | Yes (`TVD = 5.6e-17`) | Uniform $K=7$ overflows $M_{\text{ridge}}=160$ (`192` tokens) and wastes compute on $\alpha=0.25$ sessions |
| `Serialized-PerClass-Verify` | `[NOT PROMISING]` | `1,421.5 tok/s` (`15.4%` slower than NoSpec AR!), `47.75 ms/step` | Yes (`TVD = 5.6e-17`) | Separate target pass per class triples HBM weight-load latency ($3 \times 14\text{ ms}$) |
| `NoSpec-Autoregressive-Batch` | `[NOT PROMISING]` | `1,679.7 tok/s` (`24.00 tok/step`, `2.07x` slower than Waterfill) | Yes | HBM-bandwidth bound at $24 \ll M_{\text{ridge}} = 160$ |

## Reusable Verified Primitives (For Other Problems)
- **Concave Marginal-Yield Water-Filling Allocator (`allocate_waterfill_k`, Lean: `ridge_budget_zero_excess`, `ragged_strictly_saves_tokens`)**: Provably optimal greedy allocation of heterogeneous draft lengths $k_i$ under a shared Tensor Core ridge token cap.
- **Zero-Pad Ragged Shared-Pass Packing (`shared_pass_beats_serialized_weights`)**: Amortizes target HBM weight read $t_w$ across all concurrent sessions regardless of per-session draft length.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Serialized-PerClass-Verify` — Grouping heterogeneous sessions by draft length and running one target forward pass per group.
  - **`breaks_at`:** Any $G \ge 2$ serialized passes on HBM-bound 70B target models ($G=3$ yields `47.75 ms/step`, `1,421.5 tok/s`, strictly slower than non-speculative AR at `1,679.7 tok/s`).
  - **`salvage`:** Per-class calibrated $k_i^*$ itself is sound once packed into a single ragged target pass.
  - **`closeness`:** Only viable if target model weights fit entirely in on-chip SRAM with near-zero weight-load latency.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Uniform-MaxK-Padded-Verify` — Forcing uniform $K=7$ across mixed high- and low-acceptance sessions.
  - **`breaks_at`:** Heterogeneous batches where $B(K_{\max}+1) > M_{\text{ridge}}$ (`192 > 160`) and $\ge 1/3$ of sessions have $\alpha \le 0.30$ (`61.4%` wasted verify tokens, `14.0%` throughput loss).
  - **`salvage`:** Works cleanly on homogeneous batches where all sessions share $\alpha \ge 0.85$ and $B(K+1) \le M_{\text{ridge}}$.
  - **`closeness`:** Requires ragged packing + per-session $k_i^*$ calibration (`allocate_waterfill_k`) to eliminate padding waste.
- **`kind`:** `known_barrier`
  - **`strategy`:** `NoSpec-Autoregressive-Batch` — Decoding 1 token per session at $B=24$.
  - **`breaks_at`:** Batch sizes $B \ll M_{\text{ridge}}$ (`24 << 160`), leaving 85% of Tensor Core compute idle (`1,679.7 tok/s`).
  - **`salvage`:** Minimal per-step latency (`14.29 ms`) and zero wasted tokens.
  - **`closeness`:** Only competitive when batch size $B \ge M_{\text{ridge}}$ naturally saturates Tensor Cores.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Online empirical Bayes estimation of per-session $\hat{\alpha}_i(t)$ as a user transitions between prose and code blocks mid-turn.
- [ ] Combine ragged heterogeneous speculative verification with tree-structured drafts (Medusa/EAGLE) for high-$\alpha$ sessions.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 6.2:** `[Empirical Note — Promising]` Concave marginal-yield water-filling with ragged shared-pass verification (`multi-draft-parallel-verify-batch/`) achieves `3,479.9 tok/s` (`2.07x` over AR, `+14.0%` over uniform-K, `TVD = 0`) across 24 heterogeneous sessions.
- **Section 6.2:** `[Empirical Note — Not Promising / Falsified]` Serialized per-class verification (`1,421.5 tok/s`, slower than AR) and uniform max-K padded verification (`61.4%` token waste) are falsified.
