# Optimal Split-K Partitioning for FlashDecoding (`OptSplitK-FlashDec`)

> **Wave 27 Research Lab** — Closed-form + wave-aligned selection of KV sequence split count `S*` balancing H100 (`132` SM) wave occupancy against Pass-2 log-sum-exp (LSE) reduction and FP32 partial-buffer overhead across `B = 1..64` and `L_kv = 4K..512K`.

## Technical Overview

In autoregressive decode (`q_len = 1`) with GQA (`H_kv = 8, G = 8, D = 128`), standard unsplit FlashAttention-2 (`S = 1`) launches only `N0 = B * H_kv` blocks—leaving `93.9%` of H100's `132` SMs idle at `B = 1`. Conversely, static Split-K heuristics (`S = 32` or `S = 256`) regress severely at saturated batches (`B = 16..64`) due to Pass-2 LSE reduction latency, wave-tail quantization, and FP32 scratchpad writes.

`OptSplitK-FlashDec` solves the closed-form AM-GM trade-off $S_{\text{cont}} = \sqrt{A / c_{\text{red}}}$ paired with wave-aligned saturation points $\lfloor k M_{\text{SM}} / N_0 \rfloor, \lceil k M_{\text{SM}} / N_0 \rceil$ and the exact zero-wave-tail divisor $\mathrm{lcm}(M_{\text{SM}}, N_0) / N_0$ (e.g., `S* = 33` giving `8 × 33 = 264 = 2 × 132` exact waves), automatically falling back to `S* = 1` when batches are already SM-saturated.

## Lean 4 Theorem Inventory (`proofs.lean`)

Pure Lean 4 `Init` only (**0 `import Mathlib`, 0 `sorry`, 0 custom `axiom`s**; **14** `theorem` declarations, **13** domain theorems + 1 algebraic helper):
1. `lse_state_assoc` & `lse_reduce_split_equivalence` — Associativity of `(Z, O)` combine and exact equivalence of arbitrary `xs ++ ys` Split-K reduction vs unsplit FlashAttention-2.
2. `lse_rescaling_invariance` — Positive max-shift rescaling `r > 0` preserves exact rational output equivalence.
3. `sm_occupancy_utilization_bound` & `wave_capacity_covers_blocks` — Active SMs `<= M_sm` and ceiling-wave capacity `>= N0 * S`.
4. `sm_saturation_full_utilization` & `unsplit_leaves_idle_sms` — Full saturation at `N0 * S >= M_sm`, and strictly positive idle SMs `M_sm - N0 > 0` for unsplit `S = 1` when `N0 < M_sm`.
5. `zero_wave_tail_when_divisible` — Exact zero wave-tail waste `ceilDiv (N0 * S) M_sm * M_sm = N0 * S` when `M_sm ∣ (N0 * S)`.
6. `splitk_reduction_overhead_strictly_monotone` — Pass-2 LSE reduction latency strictly increases in `S`.
7. `splitk_partial_buffer_monotone` — FP32 partial `O + LSE` scratchpad strictly increases in `S`.
8. `am_gm_splitk_tradeoff_lower_bound` — Exact integer AM-GM lower bound `4 * S^2 * A * c <= (A + S^2 * c)^2`.
9. `optimal_splitk_monotone_in_kv_work` — Optimal split count `S*` is monotonically non-decreasing in KV scan work `A`.
10. `oversplit_degrades_saturated_batch` — On SM-saturated batches, any `S >= 2` with `T_red > 0` is strictly slower than unsplit `S = 1`.

## Verified Headline Metrics (`H100 SXM 132 SMs`, `3000 GB/s` HBM3, 20-Config Sweep)

- **Exact Numerical Parity:** NumPy FP64 Split-K LSE reduction matches monolithic Softmax to **`<= 2.66e-15`** across `S ∈ {1, 2, 7, 16, 32, 64}` (`< 1e-12` even at extreme logits `±800`).
- **Universal Dominance (20/20 configs):** `OptSplitK-FlashDec` matches or beats all three baselines (`FA2 S=1`, `Fixed S=32`, `OverSplit S=256`) on every `(B, L_kv)` pair:

| `B` | `L_kv` | FA2 `S=1` (`us`) | `S*` | `OptSplitK` (`us`) | Speedup vs FA2 | Active SM | Eff. HBM3 | Fixed `S=32` | OverSplit `S=256` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `4096` | `98.2` | `16` | `21.5` | `4.56×` | `97%` | `779 GB/s` | `3.66×` | `2.63×` |
| `1` | `65536` | `1482.3` | `16` | `108.0` | `13.72×` | `97%` | `2484 GB/s` | `13.08×` | `7.92×` |
| `1` | `524288` | `11817.1` | `33` | `739.3` | **`15.98×`** | **`100%`** | **`2905 GB/s`** | `15.56×` | `14.19×` |
| `4` | `524288` | `11817.1` | `33` | `2903.9` | `4.07×` | `100%` | `2958 GB/s` | `3.96×` | `3.83×` |
| `16` | `4096` | `98.2` | `1` | `98.2` | `1.00×` | `97%` | `2734 GB/s` | **`0.59×`** | **`0.43×`** |
| `64` | `16384` | `1486.5` | `1` | `1486.5` | `1.00×` | `100%` | `2889 GB/s` | `0.87×` | **`0.43×`** (`516 MB`) |
| `64` | `524288` | `47254.7` | `33` | `46218.0` | `1.02×` | `100%` | `2974 GB/s` | `1.02×` | `0.99×` |

## Reproduction Commands

```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/flashdecoding-splitk-reduction-opt
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
