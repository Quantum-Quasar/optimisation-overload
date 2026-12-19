# Ledger: Memory-Bounded Batched Beam Search with Live Prefix-Trie KV Dedup & Exact Branch-and-Bound Pruning
- **Directory:** `batched-beam-search-trie-prune/`
- **Audit Section(s):** `Sec 4.5 / Sec 6.6`
- **Verification Contract:** `python3 batched-beam-search-trie-prune/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `Exact-BnB-Trie-BeamPrune` | `[PROMISING]` | `4.65x` lower peak KV (`1,157` vs `5,376` blocks, within `1,600` bound), `1.50x` fewer node expansions (`1,691` vs `2,544`), `0` top-$B$ mismatches, `0.0e+00` score diff | Yes (exact top-$B$, `<1e-12` FP64) | $\log p \le 0$ monotonicity certifies exact branch-and-bound pruning + early stopping atop refcounted prefix-trie KV dedup |
| `LivePrefixTrie-KVDedup` | `[PROMISING]` | `3.80x` lower peak KV (`1,415` vs `5,376` blocks, within `1,600` bound), `0` KV leaks, `0` top-$B$ mismatches | Yes (exact top-$B$) | Reference-counted prefix trie deduplicates shared structured prefixes and frees dead leaves immediately |
| `Naive-DenseCopy-BeamSearch` | `[NOT PROMISING]` | `5,376` peak KV blocks (`3.36x` over `1,600`-block bound -> OOM), `2,544` expansions | Yes | Independent contiguous KV buffers per beam scale as $O(N \cdot B \cdot T)$ |
| `Heuristic-ScoreGap-Prune` | `[NOT PROMISING]` | `108/128` top-$B$ sequence mismatches (`84.4%` error), `4.2` nat score error | No (inexact) | Uncertified $\delta=0.35$ score-gap cutoff prunes branches that recover via deterministic grammar suffixes |
| `FullExpand-TrieOnly-NoBnB` | `[NOT PROMISING]` | `50.4%` more expansions (`2,544` vs `1,691`) and `22.3%` higher peak KV (`1,415` vs `1,157`) | Yes | Omits exact branch-and-bound cutoffs, expanding provably dominated partial beams |

## Reusable Verified Primitives (For Other Problems)
- **Live Reference-Counted Prefix-Trie KV Pool (`LivePrefixTrieKV`, Lean: `shared_prefix_exact_savings`, `trie_kv_conservation_invariant`)**: Zero-leak bottom-up leaf reclamation for tree-structured decoding (beam search, MCTS, and tree speculative verification).
- **Monotone-LogProb Exact Branch-and-Bound Pruner (`_run_single_item_beam`, Lean: `nll_monotone_nondecreasing`, `exact_bnb_pruning_soundness`)**: Exact zero-error pruning certificate $s_{\text{partial}} < s_B^{\text{done}}$ for any autoregressive log-prob decoder without length normalization distortion.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Naive-DenseCopy-BeamSearch` — Allocating independent physical KV blocks for every active and completed beam.
  - **`breaks_at`:** Batched structured generation with $N \ge 16, B \ge 8, T \ge 20$ under bounded HBM KV pool (`5,376` blocks vs `1,600`-block ceiling -> OOM).
  - **`salvage`:** Exact top-$B$ reference semantics serve as the gold parity oracle.
  - **`closeness`:** Viable only for $B=1$ greedy decoding or tiny single-request batch sizes ($N=1, B \le 2$).
- **`kind`:** `counterexample`
  - **`strategy`:** `Heuristic-ScoreGap-Prune` — Pruning partial beams whose score trails the current best partial beam by more than $\delta = 0.35$.
  - **`breaks_at`:** Structured grammars with branching ambiguity followed by deterministic closing spans (`108/128` top-$B$ mismatches, `4.2` nat error).
  - **`salvage`:** Candidate-level early pruning loop structure is directly reused once the heuristic threshold is replaced by the exact completed-beam bound $s_B^{\text{done}}$.
  - **`closeness`:** Acceptable only for approximate creative sampling where exact top-$B$ optimality is not required.
- **`kind`:** `gap`
  - **`strategy`:** `FullExpand-TrieOnly-NoBnB` — Deduplicating KV via prefix trie without exact branch-and-bound pruning.
  - **`breaks_at`:** Structured workloads with early EOS completions (`2,544` vs `1,691` expansions = `50.4%` wasted compute).
  - **`salvage`:** The entire `LivePrefixTrieKV` deduplication layer is preserved intact inside `Exact-BnB-Trie-BeamPrune`.
  - **`closeness`:** Matches `Exact-BnB-Trie-BeamPrune` only when all beams have identical fixed length and zero early EOS completions.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend exact branch-and-bound pruning to length-normalized scoring $\text{score} / L^\alpha$ using an admissible maximum-length denominator upper bound.
- [ ] Compose `Exact-BnB-Trie-BeamPrune` with fused FSM grammar bitmasks (`constrained-fsm-grammar-mask-zero/`) for zero-overhead structured JSON/SQL beam decoding.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.5 / 6.6:** `[Empirical Note — Promising]` Live prefix-trie KV deduplication combined with exact $\log p \le 0$ branch-and-bound pruning (`batched-beam-search-trie-prune/`) cuts peak KV memory `4.65x` (`5,376 -> 1,157` blocks) and node expansions `1.50x` (`2,544 -> 1,691`) with `0` top-$B$ mismatches and `0.0e+00` FP64 score diff.
- **Section 4.5:** `[Empirical Note — Not Promising / Falsified]` Dense per-beam KV copying (`3.36x` OOM over memory bound), heuristic score-gap pruning (`108/128` exactness mismatches), and unpruned trie expansion (`50.4%` extra expansions) are falsified.
