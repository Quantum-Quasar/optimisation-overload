# Ledger: Expert-Choice vs Token-Choice MoE Routing Padding Waste & Causal Leakage Bounds
- **Directory:** `moe-expert-choice-padding-waste/`
- **Audit Section(s):** `Wave 75 — Expert-Choice vs Token-Choice MoE Routing Padding Waste & Causal Leakage Bounds`
- **Verification Contract:** `python3 moe-expert-choice-padding-waste/verify.py` (`PASS`), `/usr/bin/lean moe-expert-choice-padding-waste/proofs.lean` (`PASS`), `pytest -q moe-expert-choice-padding-waste/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 75 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`CrossBatch-Causal-ExpertChoice`** | `[PROMISING]` | `0.0%` causal leakage, `0.0%` padding waste, `1.00x` exact load balance across Zipf `1.0..1.5`. | Exact causality (`0.0` leakage) | Batch-axis EC eliminates future-token coupling when `E` divides `B*k` |
| **`PrefixChunk-Bounded-Causal-EC`** | `[PROMISING]` | `0.0%` causal leakage, `0.0%` padding waste, `0.0%` token starvation, `1.00x` load balance. | Exact causality & conservation | Donor-swap rescue guarantees `>=1` expert per token without padding |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving zero EC waste, padding-drop identity, 50% CF=2.0 waste floor, and causal leakage bounds. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `Vanilla-Sequence-ExpertChoice`** | `[NOT PROMISING]` | Leaks future suffix logits into `>= 30%` of prefix routing decisions. | Exact zero padding, breaks causality | Sequence-axis top-C depends on future positions `t' > t` |
| **Dead End D2: `FixedCapacity-TokenChoice-CF1`** | `[NOT PROMISING]` | Suffers `>= 15%` token drop rate and `>= 15%` padding waste simultaneously at `CF=1.0`. | Exact causality, lossy drops | Zipfian skew overflows hot experts while leaving cold slots empty |
| **Dead End D3: `OverProvisioned-TokenChoice-CF2`** | `[NOT PROMISING]` | Wastes `>= 50%` of allocated expert compute slots on zero-padded entries at `CF=2.0`. | Exact causality | Padding waste floor is `>= 1 - 1/CF = 50%` |

## Reusable Verified Primitives (For Other Problems)
- **`_route_cross_batch_ec` & `_route_prefix_bounded_causal_ec`** (`moe-expert-choice-padding-waste/simulator.py`): Zero-leakage, zero-padding, starvation-free causal Expert-Choice routers.
- **Lean 4.36.0 Routing Theorems (`moe-expert-choice-padding-waste/proofs.lean`)**: `ec_zero_padding_waste`, `padding_equals_surplus_plus_drops`, `cross_batch_ec_zero_leakage`, `tc_overprovision_waste_half`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D1 — Apply vanilla Expert-Choice top-C selection across all tokens in a sequence.
  - **`breaks_at`:** Perturbing suffix positions `t >= S/2` alters `>= 30%` of prefix (`t < S/2`) expert assignments, violating autoregressive causality and breaking step-by-step decoding.
  - **`salvage`:** Top-C expert-side selection primitive is reusable once restricted to the batch axis.
  - **`closeness`:** Works only for bidirectional/encoder-only models; for causal decoders, restrict top-C to the batch axis (`CrossBatch-Causal-ExpertChoice`).
- **`kind`:** `known_barrier`
  - **`strategy`:** Dead End D2 — Run Token-Choice MoE at capacity factor `1.0` under Zipfian skew (`alpha >= 1.0`).
  - **`breaks_at`:** Drops `>= 15%` of routed token-expert assignments and wastes `>= 15%` of allocated slots as padding.
  - **`salvage`:** Preserves exact per-token causality at `B = 1`.
  - **`closeness`:** Requires either heterogeneous per-expert capacity allocation or cross-batch EC.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D3 — Over-provision uniform Token-Choice capacity factor to `2.0` to suppress drops.
  - **`breaks_at`:** Forces `>= 50%` of expert GEMM slots to be zero-padded (`paddingWaste >= E * C0`), doubling FLOPs and activation memory.
  - **`salvage`:** Lowers drop rate compared to `CF = 1.0`.
  - **`closeness`:** Replace uniform padding with `PrefixChunk-Bounded-Causal-EC` or ragged grouped GEMM.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `PrefixChunk-Bounded-Causal-EC` to dynamic microbatch sizes `B < E` by fusing with speculative draft tokens at the same causal prefix.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 75 (Expert-Choice Padding & Causality):** `[Empirical Note — Promising]` `CrossBatch-Causal-ExpertChoice` and `PrefixChunk-Bounded-Causal-EC` achieve `0.0%` causal leakage, `0.0%` padding waste, and `0.0%` token starvation with `10` Lean 4.36.0 proofs (`moe-expert-choice-padding-waste/`).
- **Wave 75:** `[Empirical Note — Not Promising / Falsified]` Vanilla sequence-axis EC (`>= 30%` causal leakage), TC at `CF=1.0` (`>= 15%` drops & padding), and TC at `CF=2.0` (`>= 50%` padding waste) are falsified (`moe-expert-choice-padding-waste/`).
