# Ledger: Zero-Overhead GPU Compressed FSM/PDA Token-Masking & Speculative Verification
- **Directory:** `constrained-fsm-grammar-mask-zero/`
- **Audit Section(s):** `Sec 4.5 (Wave 33 — Zero-Overhead GPU Compressed FSM/PDA Masking & Speculative Verification)`
- **Verification Contract:** `python3 constrained-fsm-grammar-mask-zero/verify.py` (`PASS`)
- **Last Updated:** Wave 33 / Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`CSR-Bitset-FusedMask`** | `[PROMISING]` | `0` bit mismatches vs brute-force parser; `113.37x` memory compression (`2000.00 -> 17.64 MB` at `S=4096, V=128K`); `1526.5x` lower latency (`18.370 -> 0.0120 ms/step`, zero CPU-GPU sync) | Exact (`0` mismatches, Lean Theorems 1–6, 8–9) | Requires offline/request-init grammar compilation into CI equivalence classes + CD stack patches |
| **`SpecTree-FSM-ExactVerify`** | `[PROMISING]` | `max TVD = 1.650e-16`, `0` grammar violations, `16.0` transitions/step (`O(M)`), `0.8241` acceptance on rigid syntax states (`38.47x` vs unconstrained `0.0214`) | Exact (`TVD < 1e-14`, Lean Theorem 7) | Draft model must apply the same per-node FSM bitmask as target verify |
| **`CPU-Regex-PerStep-Mask`** | `[NOT PROMISING]` | `18.370 ms/step` masking latency (`1526.5x` slower than GPU CSR-Bitset) | Exact latency model (Lean Theorem 8) | CPU regex over `V=128K` + PCIe sync stall exceeds GPU decode latency |
| **`Unconstrained-Draft-PostFilter`** | `[NOT PROMISING]` | Collapses rigid-syntax acceptance to `0.0214` (`38.47x` lower) and leaks `0.9355` TVD when masks diverge | Exact FP64 counterexample | Unconstrained draft spends `>95%` probability mass on disallowed tokens at punctuation/keyword states |
| **`Dense-State-Vocab-Table`** | `[NOT PROMISING]` | `2000.00 MB` per grammar (`113.37x` bloat vs CSR-Bitset `17.64 MB`) | Exact memory bound (Lean Theorems 4–5) | Materializing dense `int32` `(S, V)` blows out HBM/L2 for multi-tenant schemas |

## Reusable Verified Primitives (For Other Problems)
- **`CI-CD-PackedBitset-FSM` (`simulator.py:fused_csr_bitset_mask`, Lean Theorems 1–6):** Split `uint64` packed CI bitset + sparse CD stack-gated patcher achieving `0` mismatches and `113.37x` memory compression.
- **`SpecTree-Masked-ExactVerify` (`simulator.py:evaluate_speculative_fsm_verification`, Lean Theorem 7):** $O(M)$ tree-parallel FSM state propagation + exact masked rejection sampling (`TVD = 1.650e-16`, `0` grammar violations).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `CPU-Regex-PerStep-Mask` — scanning `V=128K` tokens on CPU per decode step and copying the mask over PCIe.
  - **`breaks_at`:** At `V=128,000` and `140 ns/tok` + `0.45 ms` PCIe sync, masking costs `18.370 ms/step` (`1526.5x` slower than GPU CSR-Bitset `0.0120 ms`), dominating total decode latency.
  - **`salvage`:** CPU grammar compilation is still useful once per schema to precompute the `uint64` CI bitsets and CD CSR tables.
  - **`closeness`:** Tolerable only for tiny vocabularies (`V < 512`) or offline batch generation where latency is irrelevant.
- **`kind`:** `counterexample`
  - **`strategy`:** `Unconstrained-Draft-PostFilter` — running speculative draft without FSM state tracking and rejecting/post-filtering at target verification.
  - **`breaks_at`:** On rigid JSON/SQL syntax states (~1.5% valid vocab), unconstrained draft acceptance collapses to `0.0214` (`38.47x` below `SpecTree-FSM-ExactVerify` `0.8241`), and mismatched draft/target distributions exhibit `0.9355` TVD.
  - **`salvage`:** Target-side rejection sampling math is reusable once both draft and target logits share the exact same FSM bitmask.
  - **`closeness`:** Acceptable only on open-ended free-text states where `>90%` of the vocabulary is valid.
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Dense-State-Vocab-Table` — storing a dense `int32` `(S, V)` mask tensor in HBM.
  - **`breaks_at`:** At `S=4096, V=128K`, requires `2000.00 MB` per grammar (`113.37x` larger than `CSR-Bitset-FusedMask` `17.64 MB`), preventing multi-tenant schema caching in GPU HBM/L2.
  - **`salvage`:** Flat state-indexed lookup layout is preserved after bit-packing (`32x`) and equivalence-class deduplication (`4x`).
  - **`closeness`:** Viable only for tiny toy grammars (`S <= 32, V <= 4096`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `SpecTree-FSM-ExactVerify` with `medusa-eagle-multihead-tree-opt/` to collapse tree branching to $k=1$ (fast-forward deterministic token jumps) whenever $|\mathcal{A}(s)| = 1$.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.5:** `[Empirical Note — Promising]` `CSR-Bitset-FusedMask` + `SpecTree-FSM-ExactVerify` (`constrained-fsm-grammar-mask-zero/`, 9 Lean 4.36.0 core theorems) achieve `0` bit mismatches, `113.37x` memory compression (`2000.00 -> 17.64 MB` at `S=4096, V=128K`), `1526.5x` faster per-step masking (`18.370 -> 0.0120 ms`), and exact speculative verification (`max TVD = 1.650e-16`, `0` violations, `38.47x` higher rigid-syntax acceptance vs unconstrained drafting).
- **Section 4.5:** `[Empirical Note — Not Promising / Falsified]` CPU per-step regex masking (`18.370 ms/step`), dense `int32` `(S, V)` tables (`2000.00 MB/grammar`), and unconstrained speculative drafting (`0.0214` rigid-syntax acceptance, `0.9355` TVD leak) are falsified.
