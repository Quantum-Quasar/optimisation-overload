# Graveyard: Rejected & Failed Designs

Quantitative record of naive GQA decode implementations that waste HBM bandwidth, memory capacity, or Tensor Core lanes.

## 1. Naive `repeat_interleave(K, G)` / `repeat_interleave(V, G)` Broadcast (`[NOT PROMISING]`)
- **Idea:** Expand `[B, H_kv, S, d_h]` KV tensors to `[B, H_q, S, d_h]` via `repeat_interleave` so standard MHA kernels run unchanged.
- **Failure Mode:** Allocates $(G - 1) \times$ redundant KV memory (`112.0 MB` extra per layer at `B=1, S=4096, FP16` for Llama-3 70B GQA-8; `448.0 MB` at `B=2, FP32`) and forces `8×` redundant HBM KV reads (`128.0 MB` vs `16.0 MB`), collapsing arithmetic intensity to `1.00 FLOP/Byte` (`295×` below H100's ridge point). Measured CPU wall-clock latency is **`10.26×` slower** (`185.73 ms` vs `18.10 ms`).

## 2. Zero-Copy Strided Broadcast View Without Query-Group Packing (`[NOT PROMISING]`)
- **Idea:** Avoid `repeat_interleave` memory allocation by creating a zero-stride broadcast view (`stride=0` along the `G` axis) and dispatching `H_q` independent head-wise `M=1` GEMVs.
- **Failure Mode:** Although this eliminates the copy-buffer allocation, dispatching `H_q` independent `M=1` GEMV warps/CTAs fails to guarantee register/SRAM reuse across the `G` heads (each CTA/warp still streams KV from HBM/L2 independently, paying up to `G×` HBM traffic at long contexts where KV exceeds L2) and leaves `15/16` (`93.75%`) of MMA `M=16` Tensor Core rows zero-padded (`6.25%` tile utilization vs `50.0%` at `G=8` and `100.0%` at `G=16`).

## 3. Cross-Group Query Packing (Packing `H_q` Across Different `H_kv` Groups) (`[NOT PROMISING]`)
- **Idea:** Pack all `H_q = 64` query heads into a single `M=64` WGMMA tile to fill an entire H100 WGMMA `64×64` tile at `B=1`.
- **Failure Mode:** Mathematically invalid for GQA because heads in different KV groups attend to **distinct** `(K[h_kv], V[h_kv])` tensors. Cross-group packing cannot share a single KV tile in the `N`-dimension of a single GEMM; to reach `M=64` validly when `G=8`, one must pack `(G, T_q)` across speculative/multi-token decode or batch `B` sharing a prefix KV cache (e.g., `G=8, T_q=8` -> `M=64`).

## 4. Materializing Full `[B, H_kv, G, S]` Score Matrix at Ultra-Long Context (`S >= 128K`) (`[NOT PROMISING]`)
- **Idea:** Run unpacked/untiled `[G, d_h] @ [d_h, S]` materializing the full `[B, H_kv, G, S]` attention score tensor in HBM before softmax.
- **Failure Mode:** At `S = 128K`, `H_q = 64`, `FP32` logits require `32 MB` per batch element of extra HBM write+read traffic for `S` and `P`. Fusing query-group packing with online-softmax SRAM tiling (`gqa_packed_tiled_sram`) eliminates score materialization completely while preserving exact FP64 parity (`max_abs_err <= 4.72e-16`).
