# Falsification Graveyard — `sparse-prefill-dynamic-block-mask`

Rejected naive designs and quantitative failure modes observed during Wave 22 exploration. Do not repeat without changing the exact `breaks_at` mechanism.

## 1. Unstructured Token-Level Top-K Sparse Prefill
- **`kind`:** `hardware_wall` / `regime_inversion`
- **`strategy`:** Select exact per-query top-$k$ key tokens (`0.55×` tighter token density than $64 \times 64$ block-sparse) to minimize theoretical attention FLOPs while preserving `~97.5%` attention mass recall.
- **`breaks_at`:** Irregular per-token KV index gather destroys $64 \times 64$ Tensor Core MMA tiling (dropping effective H100 BF16 utilization from `65%` to `7.5%`) and requires an $O(L^2)$ or high-overhead score scan (`55.6%–94.8%` of total FLOPs). Result: **net wall-clock regression vs. Dense FlashAttention** across $L \in \{16\text{K}, 32\text{K}, 64\text{K}\}$ (`0.16×` / `21.34 ms` at 16K, `0.30×` / `45.16 ms` at 32K, `0.62×` / `88.21 ms` at 64K), and **`44.5×–50.5×` slower** than `VertSlash-BlockPrefill` at `128K–256K` (`194.65 ms` vs. `4.37 ms`; `466.25 ms` vs. `9.24 ms`).
- **`salvage`:** Token-level top-$k$ remains useful as a theoretical recall oracle (`98.21%` at $L=2048$) and during memory-bound single-token decode ($B=1$), where GEMV is already bandwidth-bound rather than Tensor-Core-tiled.
- **`closeness`:** Revives in prefill only by coalescing selected indices into contiguous $64 \times 64$ (or $128 \times 64$) blocks (`VertSlash-BlockPrefill`, formalized in Lean 4 `block_vs_unstructured_tensorcore_dominance`).

## 2. Static Strided Block-Sparse Prefill (Fixed BOS + Fixed Periodic Stride)
- **`kind`:** `counterexample`
- **`strategy`:** Avoid online probe overhead completely by fixing a static causal block mask (local window $w=8$ blocks + BOS column + fixed periodic vertical/slash stride matching the exact block budget of `VertSlash-BlockPrefill`).
- **`breaks_at`:** Achieves high Tensor Core utilization (`58%`) and `0%` probe overhead, **but misses input- and head-dependent dynamic vertical entity columns and arbitrary-offset needle slashes**. Attention-mass recall collapses to **`50.87%`** (16K), **`49.71%`** (32K), **`49.22%`** (64K), **`49.17%`** (128K), and **`49.15%`** (256K); on the exact $L=2048$ dense-vs-sparse micro-kernel, output $L_2$ relative error explodes **`5.07×`** vs. `VertSlash-BlockPrefill` (`0.6973` vs. `0.1376`, recall `60.65%` vs. `93.15%`).
- **`salvage`:** The static local sliding window ($w=8$ blocks, `~40%` mass) and BOS sink (`col 0`) remain valid universal baseline components of the dynamic union mask.
- **`closeness`:** Revives immediately by adding the $O(PL)$ online 2D probe-head detector (`probe_detect_vertslash`), which recovers `>97.0%` recall for `<15%` latency overhead at $L \ge 128\text{K}$.

## 3. Single-Row 1D Tail Probe Projection (Conflating Vertical Columns and Slashes)
- **`kind`:** `false_step`
- **`strategy`:** Project only a single tail block row ($q = N_b - 1$) to score both vertical columns $j$ and diagonal slashes $\delta = (N_b - 1) - j$ from the same 1D score vector.
- **`breaks_at`:** On a single block row, a vertical anchor at column $j$ and a slash at offset $\delta = (N_b - 1) - j$ map to the **exact same index** and cannot be disambiguated. Vertical top-$b_v$ selection steals slash peaks and suppresses true slashes, dropping `VertSlash` recall from **`97.04%` to `71.30%`** at $L=128\text{K}$ (`-25.7` percentage points).
- **`salvage`:** Using the full 2D probe strip ($P = 64$ tail queries $\times L$ keys) keeps the exact same $O(PLd)$ compute cost while cleanly separating vertical columns (coherent under column sum) from diagonal slashes (coherent under diagonal sum $q - k = \delta$, attenuating cross-interference by $1/P = 1/64$).
- **`closeness`:** Resolved in `sim.py:probe_detect_vertslash`, restoring `97.02%–97.35%` recall across `16K–256K`.

## 4. Full-Matrix $O(L^2)$ Score Scan Before Block Mask Materialization
- **`kind`:** `overhead_exceeds_gain`
- **`strategy`:** Materialize a low-precision / downsampled full $L \times L$ attention score matrix across all query blocks before selecting top-$K$ blocks per query row.
- **`breaks_at`:** Even an `8%`-FLOP $O(L^2)$ score scan scales quadratically: at $L = 128\text{K}$, the scan alone consumes `11.26 TFLOP` (`90.8%` of total FLOPs), and at $L = 256\text{K}$ consumes `45.04 TFLOP` (`94.8%` of total FLOPs), capping total wall-clock speedup far below linear-scaling $O(L)$ prefill.
- **`salvage`:** Block-level mask execution after selection remains fast; only the $O(L^2)$ selection stage is the bottleneck.
- **`closeness`:** Replaced by $O(PL)$ tail-block probe detection ($P = 64$), whose cost is `0.137 TFLOP` at $L=256\text{K}$ (`0.024%` of dense FLOPs, `13.1%` of `VertSlash` total latency), unlocking **`94.73×`** speedup at `256K`.
