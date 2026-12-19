# Ledger: Fused Two-Stream Differential Transformer Attention
- **Directory:** `differential-transformer-fused-attn/`
- **Audit Section(s):** `Wave 57 — Fused Two-Stream Differential Transformer Attention`
- **Verification Contract:** `python3 differential-transformer-fused-attn/verify.py` (`PASS`), `/usr/bin/lean differential-transformer-fused-attn/proofs.lean` (`PASS`), `pytest -q differential-transformer-fused-attn/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 57 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Fused-SinglePass-DiffFlash`** | `[PROMISING]` | `1` V HBM read (vs `2`), `1` launch (vs `3`), `0 B` intermediate `O1/O2` HBM traffic, `< 1e-12` FP64 parity. | Exact (`< 1e-12` FP64) | Low-batch long-context decode benefits further from Split-K |
| **`Fused-SplitK-DiffDecode-SharedV`** | `[PROMISING]` | Single-pass V reuse + Split-K exact dual-LSE merge achieves `>= 1.75x` speedup over D1 and `>= 5x` noise cancellation with `< 1e-12` parity. | Exact (`< 1e-12` FP64) | Requires dual register accumulators `(O1, O2)` before epilogue |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving common-mode cancellation, linearity, and `3*V -> 2*V` KV traffic drop. | Exact (machine-checked) | Unconditional over exact integer/natural arithmetic |
| **Dead End D1: `Naive-TwoCall-FlashAttn`** | `[NOT PROMISING]` | `2x` V HBM reads, `4*oBytes` intermediate `O1/O2` traffic, `3` launches/layer; `>= 1.75x` slower than `Fused-SplitK-DiffDecode-SharedV`. | Exact reference | Double HBM V streaming + unfused subtraction kernel |
| **Dead End D2: `SingleAccum-SharedDenom-Approx`** | `[NOT PROMISING]` | Sharing a single online-softmax denominator across both streams causes `> 0.05` L-inf output error. | Lossy (broken) | Distinct partition functions `l1 != l2` cannot be merged |
| **Dead End D3: `Standard-SingleStream-Softmax`** | `[NOT PROMISING]` | Retains `>= 5x` more common-mode distractor weight mass on needle-in-a-haystack benchmarks. | Exact (single stream) | Lacks differential common-mode cancellation |

## Reusable Verified Primitives (For Other Problems)
- **`fused_singlepass_diffflash_fp64`** & **`fused_splitk_diffdecode_sharedv_fp64`** (`differential-transformer-fused-attn/simulator.py`): Exact FP64 single-pass V-shared Differential Attention and Split-K dual-LSE merge (`< 1e-12` parity).
- **Lean 4.36.0 Differential Attention Theorems (`differential-transformer-fused-attn/proofs.lean`)**: 10 zero-dependency theorems including `common_mode_exact_cancellation` and `fused_eliminates_intermediate_o_bytes`.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D1 — Implement Differential Attention as two independent FlashAttention calls plus a separate `O1 - lam * O2` + GroupNorm/RMSNorm kernel.
  - **`breaks_at`:** All decode sequence lengths (`S >= 4096`): reads `V` twice (`+33%` KV traffic), writes/reads `O1, O2`, and adds `2` extra launches (`>= 1.75x` slower).
  - **`salvage`:** Exact golden reference for numerical parity tests.
  - **`closeness`:** Fuse both streams into a single CTA sharing each SRAM `V` tile.
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D2 — Halve register accumulator pressure by sharing one running softmax denominator `l_shared` across Stream 1 and Stream 2.
  - **`breaks_at`:** Any input where Stream 1 and Stream 2 have different logit variance/mean, yielding `> 0.05` L-inf error.
  - **`salvage`:** Single-pass `V` loading is valid; only the shared denominator is invalid.
  - **`closeness`:** Keep decoupled `(m1, l1, O1)` and `(m2, l2, O2)` accumulators and subtract only after normalization.
- **`kind`:** `known_barrier`
  - **`strategy`:** Dead End D3 — Use standard single-stream softmax attention on distractor-heavy long contexts.
  - **`breaks_at`:** High common-mode distractor scores (`>= 5x` higher distractor attention mass than Differential Attention).
  - **`salvage`:** Single-stream softmax kernel structure generalizes directly to dual-stream `Fused-SinglePass-DiffFlash`.
  - **`closeness`:** Add the second differential stream with learned `lambda` cancellation.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Fused-SplitK-DiffDecode-SharedV` with FP8 KV-cache quantization and GQA-8 head grouping.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 57 (Fused Differential Transformer Attention):** `[Empirical Note — Promising]` `Fused-SinglePass-DiffFlash` and `Fused-SplitK-DiffDecode-SharedV` eliminate the second `V` HBM read and all intermediate `O1/O2` traffic (`>= 1.75x` faster than two-call FlashAttention, `>= 5x` distractor noise cancellation, `< 1e-12` FP64 parity, `10` Lean 4.36.0 proofs) (`differential-transformer-fused-attn/`).
- **Wave 57:** `[Empirical Note — Not Promising / Falsified]` Naive two-call FlashAttention (`>= 1.75x` slower), shared-denominator approximation (`> 0.05` error), and single-stream softmax under common-mode noise are falsified (`differential-transformer-fused-attn/`).
