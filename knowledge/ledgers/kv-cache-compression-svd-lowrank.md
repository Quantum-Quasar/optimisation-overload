# Ledger: Online Incremental SVD Low-Rank KV-Cache Compression
- **Directory:** `kv-cache-compression-svd-lowrank/`
- **Audit Section(s):** `Sec 4.1`
- **Verification Contract:** `python3 kv-cache-compression-svd-lowrank/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `Incremental-BrandSVD-FusedProj` | `[PROMISING]` | `5.02x` compression, `80.1%` HBM savings, `311.2 MFLOPs` (`7.12x` < FullSVD), `0.0814` K Frob err, `0.1285` Attn L2 err (`2.99x` < Static) | Approximate (`<0.09` K err); Exact FP64 (`<1e-12`) fused-vs-decomp parity | Streaming block Brand-SVD adapts to mid-sequence subspace drift while fused projection eliminates $L \times D$ HBM reads |
| `Residual-Protected-Oja-LowRank` | `[PROMISING]` | `4.45x` compression, `77.5%` HBM savings, `299.0 MFLOPs` (`7.41x` < FullSVD), `0.0802` K Frob err, `0.1294` Attn L2 err | Approximate; Exact on recent `W=64` window | Protects recency tokens losslessly while compressing historical prefix |
| `Full-Recompute-SVD-PerBlock` | `[NOT PROMISING]` | `2,214.6 MFLOPs` (`7.12x` FLOP blowup) for only `0.0014` K-error delta | Approximate (`0.0800` K err) | Quadratic $O((L^2/B)D^2)$ recomputation cost explodes as context grows |
| `Static-Prefill-Basis-NoUpdate` | `[NOT PROMISING]` | `0.2296` K err (`2.82x` worse), `0.3836` Attn L2 err (`2.99x` worse) | Approximate (unbounded on drift) | Frozen prefill basis cannot represent orthogonal directions emerging during generation |
| `Naive-Decompress-Before-Attn` | `[NOT PROMISING]` | `-119.9%` HBM savings (`2.20x` MORE HBM bytes than uncompressed KV) | Same accuracy as Brand-SVD | Materializing $\hat{K}=C_K U_K^\top$ in HBM destroys memory-bandwidth benefits |

## Reusable Verified Primitives (For Other Problems)
- **Fused Subspace Projection Attention (`fused_lowrank_attention`, Lean: `fused_projection_beats_naive_decompress`, `fused_query_flops_smaller`)**: Computes $(q U_K) C_K^\top$ and $(w C_V) U_V^\top$ with `<1e-12` FP64 parity vs. explicit decompression and $5.02\times$ lower HBM bandwidth.
- **Streaming Block Brand-SVD (`brand_incremental_svd`, Lean: `lowrank_storage_strictly_smaller`)**: Maintains orthonormal $U \in \mathbb{R}^{D \times r}$ (`<1e-11` orthogonality error) in $O(L D r)$ streaming FLOPs.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Full-Recompute-SVD-PerBlock` — Recomputing full $L \times D$ SVD every $B=64$ tokens.
  - **`breaks_at`:** Context length $L \ge 2{,}048$ (`2,214.6 MFLOPs` vs `311.2 MFLOPs` for Brand-SVD, scaling quadratically in $L$).
  - **`salvage`:** Provides the offline Eckart-Young lower bound (`0.0800` K err) for calibrating streaming methods.
  - **`closeness`:** Only viable for offline one-shot prefill compression where $L$ is fixed and never extended.
- **`kind`:** `counterexample`
  - **`strategy`:** `Static-Prefill-Basis-NoUpdate` — Fitting PCA basis $U_0$ on the initial 256 prefill tokens and freezing it.
  - **`breaks_at`:** Mid-stream topic/subspace drift (8 new orthogonal directions at $t = L/2$): attention output L2 error spikes to `0.3836` (`2.99x` worse than incremental Brand-SVD).
  - **`salvage`:** Very low compression FLOPs (`41.9 MFLOPs`) when KV distribution is strictly stationary.
  - **`closeness`:** Viable only for fixed-domain templates with zero subspace rotation during decode.
- **`kind`:** `false_step`
  - **`strategy`:** `Naive-Decompress-Before-Attn` — Decompressing $C_K U_K^\top, C_V U_V^\top$ into HBM before calling standard FlashAttention.
  - **`breaks_at`:** Every decode step: HBM traffic is `hbm_comp + 2 * hbm_full` (`-119.9%` HBM savings, i.e., `2.20x` worse than uncompressed KV).
  - **`salvage`:** Compression storage footprint in HBM capacity is still reduced by `5.02x` when idle.
  - **`closeness`:** Requires fusing $q U_K$ and $w C_V$ inside registers/SRAM (`fused_lowrank_attention`) to realize bandwidth speedup.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Incremental-BrandSVD-FusedProj` with FP8/INT4 quantization of coefficients $C_K, C_V$ for $>12\times$ total KV compression.
- [ ] Implement a Triton/CUDA fused projection FlashDecoding kernel keeping $U_K, U_V$ resident in shared memory.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.1:** `[Empirical Note — Promising]` Online Brand-SVD KV compression with fused subspace projection (`kv-cache-compression-svd-lowrank/`) achieves `5.02x` KV compression, `80.1%` HBM savings, `7.12x` lower FLOPs than per-block full SVD, and `2.99x` lower attention L2 error than static prefill bases under subspace drift.
- **Section 4.1:** `[Empirical Note — Not Promising / Falsified]` Per-block full SVD recomputation (`7.12x` FLOP blowup), static prefill-only PCA bases (`0.3836` Attn L2 error on drift), and naive HBM decompression before attention (`-119.9%` HBM savings) are falsified.
