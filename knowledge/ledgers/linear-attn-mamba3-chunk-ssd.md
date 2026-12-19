# Ledger: Chunked SSD / Mamba-3 & Gated DeltaNet Fused Tensor Core Kernels at 1M+ Context
- **Directory:** `linear-attn-mamba3-chunk-ssd/`
- **Audit Section(s):** `Sec 4.4 / Sec 5.2 (Wave 27 — Linear Attention & Hybrid SSM)`
- **Verification Contract:** `python3 linear-attn-mamba3-chunk-ssd/verify.py` (`PASS`)
- **Last Updated:** Wave 27 / Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`LogStabilized-ChunkSSD-WY`** | `[PROMISING]` | Exact FP64 parity (`2.442e-15` SSD; `1.998e-15` out / `3.109e-15` state Gated DeltaNet WY); cuts 1M-context FP32 cancellation `18,454x` (`5.970e-3 -> 3.235e-7`) & prevents BF16 collapse (`0.965 -> 3.235e-7`); `85.33x` prefill speedup over SeqScan on B200 (`549.76 -> 6.44 ms`, `85.33 FLOP/B`, `64.0 KB` WY SRAM) & H100 (`1,312.85 -> 15.38 ms`) | Exact (`<1e-13` FP64 parity; 10 Lean 4.36.0 theorems) | Requires chunk size `Q <= 128` for FP32 WY block to fit in `228–256 KB` SM SRAM (`64.0 KB` at `Q=128`); `Q > 256` spills SRAM |
| **`HybridAlloc-OptKV`** | `[PROMISING]` | Cuts 1M-context 70B-GQA8 state memory `7.97x` at 1:7 ratio (`320.00 -> 40.14 GiB`, decode HBM `42.95 -> 5.41 ms/tok`) & `15.88x` at 1:15 (`20.15 GiB`, `2.72 ms/tok`), fitting on 1x 192 GB B200 while keeping `100.0%` MQAR recall at `K=256` needles | Exact memory/bandwidth accounting + exact softmax recall | Requires `>= 1` global softmax layer per 8–16 layers to prevent rank-bottleneck recall collapse |
| **`GlobalCumsum-FP32-SSD`** | `[NOT PROMISING]` | At 1M context (`|g_prefix| = 57,668.2`), global FP32 cumsum inflates `L_mat` error `18,454x` (`5.970e-3`, `Y` rel L2 `3.450e-3`) and collapses BF16 (`L_mat` err `0.965`, `Y` rel L2 `1.129`); naive FP32 cumprod underflows to `0.0` at token `1,613` | Exact IEEE-754 FP32/BF16 simulation | Unreset prefix sum exhausts mantissa bits linearly with `L`; always reset at chunk boundaries |
| **`Unchunked-SeqScan-Recurrence`** | `[NOT PROMISING]` | Memory-bandwidth bound at `0.50 FLOP/B` (`0.18%` MFU on B200), taking `549.76 ms/layer` (B200) and `1,312.85 ms/layer` (H100) for 1M prefill (`85.33x` slower than `LogStabilized-ChunkSSD-WY`) | Exact hardware roofline & Lean Theorem 4 | Only viable during single-token autoregressive decode (`Q = 1`), never for prefill |
| **`PureSSM-NoSoftmax-Recall`** | `[NOT PROMISING]` | Collapses on MQAR once `K > d_state` (`d_state = 64`): accuracy drops from `100.0%` (`K=16`) to `92.2%` (`K=64`), `50.0%` (`K=128`), and `25.8%` (`K=256`) vs `100.0%` for `HybridAlloc-OptKV` | Exact rank bound (Lean Theorem 8) & numerical simulation | Fixed-rank linear/DeltaNet state cannot store `> d_state` orthogonal key-value associations without interference |
| **`Uniform-FullSoftmax-1M`** | `[NOT PROMISING]` | Requires `320.00 GiB` KV cache per 1M-token 70B-GQA8 request (strict OOM on 1x 192 GB B200 & 1x 80 GB H100) and `42.95 ms/tok` decode HBM scan (`7.94x–15.79x` slower than `HybridAlloc-OptKV`) | Exact HBM accounting (Lean Theorem 9) | Only viable below `~300K` tokens on 1x B200 or across multi-GPU TP/CP clusters |

## Reusable Verified Primitives (For Other Problems)
- **`ChunkLocal-LogDecay-Reset` (`ssd_kernels.py:ssd_chunk_local_stabilized`, Lean Theorems 1–2):** Resets cumulative log-decay `g_loc = cumsum(log_a[cQ:(c+1)Q])` at every chunk boundary so intra-chunk differences `g_i - g_j` are invariant to total context length `L` (`3.235e-7` FP32 error at 1M context, `2.442e-15` FP64 parity).
- **`Fused-ChunkWY-DeltaNet` (`ssd_kernels.py:gated_deltanet_chunk_wy`, Lean Theorem 5):** Exact unit-lower-triangular WY transformation `(I + A_strict)^{-1}` (`det = 1` unconditionally) turning `Q`-step Gated DeltaNet updates into pure Tensor Core GEMMs (`1.998e-15` FP64 output parity, `64.0 KB` SRAM at `Q=128`).
- **`HybridAlloc-OptKV` (`ssd_kernels.py:hybrid_kv_allocator_analysis`, Lean Theorems 6–10):** Closed-form 1:7 / 1:15 Softmax-SSM layer allocator achieving `7.97x–15.88x` 1M-context memory reduction while retaining `100.0%` associative recall.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** `GlobalCumsum-FP32-SSD` — computing a single global cumulative sum `g_t = sum_{s=1}^t log(a_s)` in FP32/BF16 across the full sequence and forming `exp(g_i - g_j)`.
  - **`breaks_at`:** At `L = 1,048,576` with `log_a in [-0.10, -0.01]`, `|g_prefix| = 57,668.2` (`ulp_FP32 = 3.91e-3`, `ulp_BF16 = 256.0`), inflating `L_mat` error `18,454x` to `5.970e-3` in FP32 and collapsing BF16 to `0.965` (`Y` rel L2 `1.129`). Naive FP32 `cumprod` underflows to `0.0` at token `1,613`.
  - **`salvage`:** The exact same intra-chunk/inter-chunk SSD algebra succeeds with `3.235e-7` FP32 accuracy once `g_loc` is reset to `0` at every chunk boundary.
  - **`closeness`:** Only stays `<1e-5` in FP32 for short sequences (`L < 2,048` where `|g_prefix| < 120`), or if the global prefix sum is maintained strictly in FP64.
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Unchunked-SeqScan-Recurrence` — executing token-by-token SSM/DeltaNet recurrence during prefill without chunked GEMM blocking.
  - **`breaks_at`:** HBM state read+write every token caps arithmetic intensity at `0.50 FLOP/B` (`0.18%` MFU on B200), taking `549.76 ms/layer` on B200 and `1,312.85 ms/layer` on H100 (`85.33x` slower than `Q=128` chunked SSD).
  - **`salvage`:** The exact recurrence is the optimal decode kernel (`Q = 1`) where HBM traffic is `O(1)` vs `O(L)` for softmax.
  - **`closeness`:** Would require `>170x` higher HBM bandwidth (or full-layer on-chip SRAM residency for the entire model) to match Tensor Core chunked GEMM throughput during prefill.
- **`kind`:** `known_barrier`
  - **`strategy`:** `PureSSM-NoSoftmax-Recall` — removing all softmax attention layers to keep total state `O(1)` at 1M context.
  - **`breaks_at`:** When distinct key-value associations `K` exceed `d_state` (`d_state = 64`), rank interference drops MQAR retrieval accuracy to `50.0%` (`K=128`) and `25.8%` (`K=256`).
  - **`salvage`:** SSM/DeltaNet layers remain ideal for `87.5%–93.75%` of network depth (70–75 of 80 layers) when paired with 1:7 or 1:15 interleaved softmax layers.
  - **`closeness`:** Works only when active recall cardinality stays strictly `K <= d_state / 2` or when augmented with external retrieval/softmax layers.
- **`kind`:** `hardware_wall`
  - **`strategy`:** `Uniform-FullSoftmax-1M` — running 100% dense softmax attention across all 80 layers at 1M context.
  - **`breaks_at`:** Single-request KV cache reaches `320.00 GiB` (70B-GQA8, FP16), exceeding 1x 192 GB B200 by `128.00 GiB` (strict OOM) and requiring `42.95 ms/tok` decode HBM scan.
  - **`salvage`:** Retaining just `1/8` to `1/16` of layers as softmax (`HybridAlloc-OptKV`) cuts KV memory `7.97x–15.88x` while preserving `100.0%` associative recall.
  - **`closeness`:** Requires either `>= 2–4` B200 GPUs per request, MLA/FP4 KV compression, or hybrid SSM interleaving.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `Fused-ChunkWY-DeltaNet` to negative eigenvalues (`beta_t in (1, 2]`, Householder reflections) with FP8/FP4 Tensor Core micro-scaling inside the WY GEMM tiles.
- [ ] Co-optimize `HybridAlloc-OptKV` with HBM4-PIM sparse KV pre-filtering (`ten-million-ctx-memory-fabric/`) to push 1:15 hybrid models to 10M+ context on a single GPU.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.4 / 5.2:** `[Empirical Note — Promising]` `LogStabilized-ChunkSSD-WY` + `HybridAlloc-OptKV` (`linear-attn-mamba3-chunk-ssd/`, 10 Lean 4.36.0 core theorems) achieve exact FP64 parity (`2.442e-15` SSD; `1.998e-15` Gated DeltaNet WY), cut 1M-context FP32 decay cancellation `18,454x` (`5.970e-3 -> 3.235e-7`), deliver `85.33x` prefill speedup over sequential scans on B200/H100 (`64.0 KB` WY SRAM), and reduce 1M-context 70B-GQA8 memory `7.97x–15.88x` (`320.00 -> 40.14 / 20.15 GiB`) with `100.0%` MQAR recall.
- **Section 4.4 / 5.2:** `[Empirical Note — Not Promising / Falsified]` Four 1M-context linear/hybrid baselines are falsified in `linear-attn-mamba3-chunk-ssd/`: unreset global cumsum SSD (`18,454x` FP32 cancellation, `0.965` BF16 collapse), unchunked sequential scan (`0.18%` B200 MFU, `85.33x` slower), pure SSM without softmax (`25.8%` MQAR at `K=256 > d_state=64`), and uniform 100% softmax (`320.00 GiB` OOM on 192 GB B200).
