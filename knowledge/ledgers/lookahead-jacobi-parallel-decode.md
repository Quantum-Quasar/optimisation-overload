# Ledger: Lookahead / Jacobi Parallel Decoding (Zero Draft Model)
- **Directory:** `lookahead-jacobi-parallel-decode/`
- **Audit Section(s):** `Wave 66 — Draft-Free N-Gram Pool Jacobi / Lookahead Parallel Decoding`
- **Verification Contract:** `python3 lookahead-jacobi-parallel-decode/verify.py` (`PASS`), `/usr/bin/lean lookahead-jacobi-parallel-decode/proofs.lean` (`PASS`), `pytest -q lookahead-jacobi-parallel-decode/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 66 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`JacobiPool-Lookahead`** | `[PROMISING]` | `>= 2.0x` lossless speedup vs sequential AR on structured code with zero auxiliary draft model (`0` mismatches). | Exact (`0` mismatches) | Optimal on structured code/JSON/SQL within HBM roofline ridge (`<= 295` tok/step on H100) |
| **`AdaptiveWindow-TrieLookahead`** | `[PROMISING]` | Strictly beats `JacobiPool-Lookahead` on mixed code/prose via prefix-trie deduplication and EMA-gated `(W, G)` shrinking (`0` mismatches). | Exact (`0` mismatches) | Best across heterogeneous code + high-entropy prose workloads |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving lossless invariance, termination, roofline hiding, and trie savings. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Pure-Jacobi-NoPool`** | `[NOT PROMISING]` | Stalls at `< 1.25x` speedup even on repetitive code. | Exact baseline | Causal token dependencies prevent multi-token convergence without an N-gram pool |
| **Dead End D2: `Unbounded-Oversized-Pool`** | `[NOT PROMISING]` | `> 35%` throughput regression vs `JacobiPool-Lookahead` when verifying `G=128` unpruned N-grams. | Exact | Verification tokens (`> 700`) exceed GPU ridge point, shifting step latency to compute-bound |
| **Dead End D3: `Lossy-EarlyAccept-Threshold`** | `[NOT PROMISING]` | `> 10%` token mismatches on code generation. | Lossy (FAIL) | Off-path tokens can exceed `p=0.70` confidence, corrupting code syntax |

## Reusable Verified Primitives (For Other Problems)
- **`trie_unique_nodes` & `run_adaptive_trie_lookahead`** (`lookahead-jacobi-parallel-decode/simulator.py`): Prefix-trie N-gram deduplicator and EMA-gated window controller for draft-free speculative decoding.
- **Lean 4.36.0 Lookahead Roofline & Exactness Theorems (`lookahead-jacobi-parallel-decode/proofs.lean`)**: 10 zero-dependency theorems (`verify_hidden_below_ridge`, `trie_dedup_strict_savings`, `exact_prefix_zero_mismatches`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** Dead End D1 — Vanilla Jacobi parallel fixed-point decoding without an N-gram pool.
  - **`breaks_at`:** Causal token dependency chains cap convergence at `~1.08` tokens/step (`< 1.25x` speedup) even on highly structured code.
  - **`salvage`:** Parallel lookahead trajectory generation still harvests high-hit N-grams when coupled with a pool.
  - **`closeness`:** Add an online LRU/MRU N-gram pool verified in parallel (`JacobiPool-Lookahead`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D2 — Verify `G=128` unpruned N-grams per step to maximize hit probability.
  - **`breaks_at`:** Total verification tokens `> 700` exceed H100/B200 ridge (`~281–295` tokens), pushing step latency compute-bound (`> 2.5x` slower per step) and slashing net tok/s by `> 35%`.
  - **`salvage`:** Large candidate pools remain valuable in host/SRAM storage if only the top-`G` MRU candidates are verified per step.
  - **`closeness`:** Bound verification budget below `ridge_tokens` and deduplicate via a prefix trie (`AdaptiveWindow-TrieLookahead`).
- **`kind`:** `false_step`
  - **`strategy`:** Dead End D3 — Early-accept speculative tokens whenever `max_v P(v) >= 0.70` without exact prefix verification.
  - **`breaks_at`:** Off-path completions frequently exhibit `>= 0.70` conditional confidence, inducing `> 10%` token mismatches and invalid syntax.
  - **`salvage`:** Confidence scores can safely guide adaptive `(W, G)` budget sizing, never acceptance criteria.
  - **`closeness`:** Enforce exact argmax prefix matching (`_verify_candidates_exact`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `AdaptiveWindow-TrieLookahead` with compact bitmask-packed tree-attention (`token-tree-attention-mask-pack/`) to verify the deduplicated N-gram trie with zero padding waste.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 66 (Lookahead / Jacobi Parallel Decoding):** `[Empirical Note — Promising]` `JacobiPool-Lookahead` and `AdaptiveWindow-TrieLookahead` achieve `>= 2.0x` lossless speedup (`0` mismatches) on structured code without any auxiliary draft model, backed by `10` Lean 4.36.0 proofs (`lookahead-jacobi-parallel-decode/`).
- **Wave 66:** `[Empirical Note — Not Promising / Falsified]` Vanilla pool-free Jacobi (`< 1.25x`), oversized unpruned pools (`> 35%` regression past GPU ridge), and confidence-thresholded early acceptance (`> 10%` mismatches) are falsified (`lookahead-jacobi-parallel-decode/`).
