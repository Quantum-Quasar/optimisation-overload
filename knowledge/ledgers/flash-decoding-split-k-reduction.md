# Ledger: FlashDecoding Split-K Partition Count & Log-Sum-Exp Reduction Overhead Optimization
- **Directory:** `flash-decoding-split-k-reduction/`
- **Audit Section(s):** `Wave 74 — Attention Variants & State-Space Hybrids (FlashDecoding Split-K)`
- **Verification Contract:** `python3 flash-decoding-split-k-reduction/verify.py` (`PASS`), `/usr/bin/lean flash-decoding-split-k-reduction/proofs.lean` (`PASS`), `pytest -q flash-decoding-split-k-reduction/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 74 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`Wave-Quantized-SplitK-Selector`** | `[PROMISING]` | Achieves `97%–100%` SM utilization (`P=16` at 32K, `P=33` at 128K on H100; `P=9` on B200), cutting scratchpad by `31x–228x` vs D2. | Exact (`0.00e+00` FP64) | Eliminates tail-wave bubbles and Stage-2 I/O bloat |
| **`Tree-LSE-Fused-Epilogue-Reduction`** | `[PROMISING]` | `14.1x–15.6x` faster than D1 (`B=1`) and `1.71x–3.16x` faster than D2 (`47.3 us` at 32K, `169.7 us` at 128K, `143.8 us` on B200); `0` FP32 NaNs on `+120` logits. | Exact (`0.00e+00` FP64) | `O(log2 P)` reduction depth + global-max stability |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving wave quantization, tail-wave penalty, `128x` scratchpad inflation, and `O(log2 P)` tree depth. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `No-SplitK-FlashAttn-Decode`** | `[NOT PROMISING]` | `6.1%` SM utilization on H100 (`B=1, H_kv=8`), running `14.1x–15.6x` slower (`664.7 us` at 32K, `2647.9 us` at 128K). | Exact | Severe SM underutilization when `B * H_kv << S` |
| **Dead End D2: `Max-Granularity-OverSplit`** | `[NOT PROMISING]` | `P = 512..2048` inflates Stage-2 scratchpad by `31x–228x` and slows decode by `1.71x–3.16x` (`473.6 us` vs `169.7 us` at 128K). | Exact | Stage-2 scratchpad I/O + linear scan overhead dominates |
| **Dead End D3: `Naive-Unstabilized-Exp-Reduction`** | `[NOT PROMISING]` | Produces `64/64` `NaN`s in FP32 when logits reach `~+120` (`> 88.7` FP32 `exp` overflow threshold). | Catastrophic NaN | Missing global max subtraction `m* = max(m_p)` |

## Reusable Verified Primitives (For Other Problems)
- **`eval_alg2_tree_lse_fused_splitk` & `pairwise_tree_lse_merge_fp64`** (`flash-decoding-split-k-reduction/simulator.py`): Wave-quantized Split-K planner and numerically exact pairwise tree LSE reducer.
- **Lean 4.36.0 Wave-Quantization Theorems (`flash-decoding-split-k-reduction/proofs.lean`)**: 10 zero-dependency theorems (`exact_wave_quantization`, `tail_wave_penalty_on_overflow`, `oversplit_scratchpad_128x`, `tree_depth_exp_growth`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Dead End D1 — Run FlashAttention decode without Split-K (`P = 1`), parallelizing only over `B * H_kv`.
  - **`breaks_at`:** At `B = 1, H_kv = 8` on H100 (`132` SMs), only `8 / 132 = 6.1%` of SMs are active, yielding `14.1x–15.6x` slowdown vs Alg 2.
  - **`salvage`:** Zero Stage-2 overhead; still optimal when `B * H_kv >= S` (large batch size `B >= 17` for `H_kv = 8`).
  - **`closeness`:** Enable wave-quantized Split-K whenever `B * H_kv < S` (`Wave-Quantized-SplitK-Selector`).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Dead End D2 — Maximize parallelism by setting `P = L / B_c` (`512–2048` splits).
  - **`breaks_at`:** Once `B * H_kv * P >= S`, extra splits add Stage-2 scratchpad traffic `O(B * H_q * P * d)` (`31x–228x` larger) and reduction latency (`1.71x–3.16x` slower overall).
  - **`salvage`:** Stage-1 KV tile inner loop is unchanged.
  - **`closeness`:** Cap `P` to exact SM wave boundaries `floor(k * S / (B * H_kv))` minimizing `T_1(P) + T_2(P)`.
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D3 — Combine split outputs using unshifted `exp(m_p) * l_p`.
  - **`breaks_at`:** Overflows FP32 `exp` at `m_p > 88.7`, turning `64/64` output dimensions into `NaN` on `+120` shifted logits.
  - **`salvage`:** Local per-split online softmax `(O_p, m_p, l_p)` is still valid.
  - **`closeness`:** Subtract pairwise `m_new = max(m_0, m_1)` before exponentiating (`Tree-LSE-Fused-Epilogue-Reduction`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `Wave-Quantized-SplitK-Selector` to heterogeneous-length ragged decode batches via dynamic per-sequence Split-K work queues.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 74 (FlashDecoding Split-K Partition & LSE Reduction):** `[Empirical Note — Promising]` `Wave-Quantized-SplitK-Selector` and `Tree-LSE-Fused-Epilogue-Reduction` achieve `14.1x–15.6x` speedup over no-SplitK (`B=1`), `1.71x–3.16x` speedup and `31x–228x` smaller scratchpad over max-oversplit, `0.00e+00` FP64 parity, `0` FP32 NaNs, and `10` verified Lean 4.36.0 theorems (`flash-decoding-split-k-reduction/`).
- **Wave 74:** `[Empirical Note — Not Promising / Falsified]` No-SplitK decode (`6.1%` H100 SM util), max-granularity oversplitting (`31x–228x` scratchpad bloat), and unstabilized `exp(m_p)` LSE reduction (`64/64` FP32 NaNs) are falsified (`flash-decoding-split-k-reduction/`).
