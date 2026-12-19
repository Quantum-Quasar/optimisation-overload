# Graveyard: Failed & Rejected Designs (`flashdecoding-splitk-reduction-opt`)

Every rejected design below is paired with its exact quantitative `breaks_at` threshold on H100 SXM (`132` SMs, `3000 GB/s` HBM3, Llama-3 70B GQA `H_kv=8, G=8, D=128`), verified by `sim.py` and `verify.py`.

## 1. Unsplit FlashAttention-2 (`S = 1`) for Low-Batch Long-Context Decode
- **Kind:** `hardware_wall`
- **Strategy:** Parallelize decode attention solely across `(batch, kv_head)` (`N0 = B * H_kv` blocks) without Split-K KV partitioning.
- **Breaks At:** Any regime with `N0 < 132` (all `B <= 16` for `H_kv = 8`). At `B = 1` (`N0 = 8`), only **`6.1%`** (`8 / 132`) of H100 SMs are active (`unsplit_leaves_idle_sms` in `proofs.lean`), inflating `L_kv = 512K` latency to **`11,817.1 us`** vs **`739.3 us`** (`15.98×` slower than `OptSplitK-FlashDec`, achieving only `182 GB/s` vs `2,905 GB/s` HBM3).
- **Salvage:** Strictly optimal (`S* = 1`) at saturated batches `B >= 16` with short/medium KV lengths (`L_kv <= 64K`), where Pass-2 LSE launch overhead exceeds any wave-tail gain.

## 2. Fixed Split-K (`S = 32`) Across All Batch Sizes
- **Kind:** `regime_inversion`
- **Strategy:** Hard-code a static split count `S = 32` (a common production heuristic tuned for `B = 1`) regardless of batch size `B` and KV length `L_kv`.
- **Breaks At:** Saturated batches `B >= 16` with `L_kv <= 64K`. At `B = 16, L_kv = 4096`, `S = 32` regresses to **`0.59×`** (`165.9 us` vs `98.2 us` FA2 — **`1.69×` slower**); at `B = 64, L_kv = 4096`, it regresses to **`0.61×`** (`619.2 us` vs `379.2 us`), wasting `64.5 MB` of FP32 scratchpad and `18.7–56.7 us` on Pass-2 LSE reduction (`oversplit_degrades_saturated_batch` in `proofs.lean`).
- **Salvage:** Competitive only at `B = 1` with `L_kv >= 64K` (`13.08×–15.56×`), though still `2.6%–4.7%` slower than wave-aligned `S* = 33` (`8 * 33 = 264 = 2 * 132`, exact zero wave tail).

## 3. Naive Over-Split (`S = 256`) Ignoring Tile Granularity & Scratchpad Explosion
- **Kind:** `overhead_exceeds_gain`
- **Strategy:** Maximize KV parallelism by splitting into `S = 256` chunks (or `L_kv / 64` at short KV) to guarantee SM saturation across all regimes.
- **Breaks At:**
  - Latency wall: Regresses to **`0.43×`** (`2.30×` slower than FA2) at both `B = 16, L_kv = 4096` (`226.2 us` vs `98.2 us`) and `B = 64, L_kv = 16384` (`3,418.4 us` vs `1,486.5 us`, where Pass-2 LSE reduction alone burns **`411.6 us`**).
  - Memory wall: At `B = 64, S = 256`, FP32 partial `O + LSE` scratchpad swells to **`516.0 MB`** per attention layer (`splitk_partial_buffer_monotone` in `proofs.lean`), vs `0.0 MB` at `S* = 1` (`L_kv <= 64K`) or `1.04 MB` at `B = 1, S* = 33`.
- **Salvage:** None in single-GPU H100 decode; useful only if `H_kv = 1` (pure MQA) on future `>= 256`-SM GPUs at `L_kv >= 256K`.

## 4. Naive Unshifted `exp(logits)` Split-K Accumulation (Without Max-Shift LSE Rescaling)
- **Kind:** `counterexample`
- **Strategy:** Accumulate raw `sum(exp(logits))` and `sum(exp(logits) * V)` across Split-K partitions without per-split max tracking `m_s` and global max rescaling `exp(m_s - m_global)`.
- **Breaks At:** Any attention score `q·k / sqrt(D) > 88.7` in FP32 (or `> 709.7` in FP64), where raw `exp(logits)` overflows to `inf` and produces `NaN` outputs (`inf / inf`), whereas max-shifted associative LSE reduction (`lse_rescaling_invariance` in `proofs.lean`) remains finite with `< 1e-12` error even at logit scales `+/- 800`.
- **Salvage:** The linear `(Z, O)` monoid addition (`lse_state_assoc`) is exact once rescaled to the common global max `m_global = max_s m_s`.
