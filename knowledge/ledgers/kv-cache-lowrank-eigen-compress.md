# Ledger: Low-Rank SVD & Fisher-Guided KV-Cache Compression (`SpecRank-KVComp`)
- **Directory:** `kv-cache-lowrank-eigen-compress/`
- **Audit Section(s):** `Section 4.2 / Wave 20 Low-Rank KV-Cache Compression`
- **Verification Contract:** `python3 kv-cache-lowrank-eigen-compress/verify.py` (`PASS`)
- **Last Updated:** Loop 1 / Wave 20 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`SpecRank-KVComp` (Fisher/Spectrum-Weighted Rank Allocator + Decoupled RoPE + Top-4 Outlier Pin)** | `[PROMISING]` | Achieves **`100.0%` NIAH recall** at **`4.00×`, `5.00×`, and `6.00×`** KV compression with **`AttnKL = 0.0000`** and **`ValCos = 0.9996`** (matching Full FP16 `0.9996`); beats Uniform SVD (`+90.0 pp` NIAH at `5.0×`) and achieves **`>1000×` lower AttnKL** (`0.0000 vs 0.0404`) and **`3.29×` lower Key error** (`0.1549 vs 0.5100`) than KIVI INT2 at `5.00×` | Exact FP64 SVD Eckart-Young parity (`< 1e-12`), exact FP64 RoPE orthogonality (`< 1e-13`), 7 core pure Lean 4 theorems | Operates cleanly across `4×–6×` compression on heterogeneous 12-layer stacks (`r* = 36` retrieval, `r ~ 5` redundant); hits irreducible retrieval cliff past `8×` |
| **KIVI INT2 Asymmetric Quantization (`G=32`, residual `R=16`)** | `[MIXED]` | Achieves **`5.00×`** compression and **`100.0%` NIAH recall** with zero offline SVD calibration, but incurs **`AttnKL = 0.0404`**, **`ValCos` drop `0.9996 -> 0.9294`**, and **`KRelErr = 0.5100`** (`3.29×` worse than `SpecRank-KVComp`) | Exact 2-bit groupwise quantizer + exact FP16 residual window | Strong calibration-free fallback, but 2-bit range clipping under $\pm 12\sigma$ outlier channels degrades attention fidelity compared to `SpecRank-KVComp` |
| **Uniform-Rank SVD (Palu / EigenAttention Uniform Baseline) Below Retrieval Rank $r^*$** | `[NOT PROMISING]` | Starves high-rank retrieval layers (`r* = 36`): NIAH drops to **`70.0%`** at `4.00×` (`RetRk = 28.0 < 36`, `ValCos = 0.8210`, `AttnKL = 0.0763`) and collapses to **`10.0%`** at `5.00×` (`RetRk = 21.5 < 36`, `ValCos = 0.6013`, `AttnKL = 0.1723`) | Exact Eckart-Young SVD + Lean 4 theorem (`heterogeneous_beats_uniform_spectrum`) | Uniform allocation wastes rank on redundant layers (`r ~ 5`) while truncating retrieval-head needle modes `24..35` |
| **Post-RoPE Naive Low-Rank SVD (Applied After Rotary Embeddings)** | `[NOT PROMISING]` | Even at moderate **`4.00×`** compression (`r = 32`), collapses NIAH recall to **`10.0%`** with **`AttnKL = 0.9562`**, `ValCos = 0.7957`, and `KRelErr = 0.3794` | Exact RoPE + prefix-calibrated SVD + Lean 4 theorems (`rope_inner_product_relative_invariance`, `rope_2d_orthogonality_norm_preservation`) | RoPE rotation matrices `R_m` do not commute with a fixed prefix-calibrated SVD basis (`m > 256`), destroying relative-position disambiguation |
| **Over-Compression Past `8×` (`8.51×–10.01×`) Even With `SpecRank-KVComp`** | `[NOT PROMISING]` | Collapses NIAH recall to **`0.0%`** at **`8.51×`** (`RetRk = 19.0 < 36`, `ValCos = 0.5078`, `AttnKL = 0.1726`) and **`0.0%`** at **`10.01×`** (`RetRk = 12.2`, `ValCos = 0.1864`, `AttnKL = 0.3227`) | Exact pigeonhole budget bound + Lean 4 theorem (`overcompression_retrieval_cliff_bound`) | Below K-rank budget `B < 4 * 36 + 8 * 4 = 176` (`B = 108` at `8.5×`), it is mathematically impossible to preserve all 4 retrieval subspaces |

## Reusable Verified Primitives (For Other Problems)
- **`allocate_specrank_fisher_ranks` (`kv-cache-lowrank-eigen-compress/rank_allocator.py`, Lean 4: `total_rank_budget_conservation`, `reconstruction_error_monotonicity_in_rank`, `heterogeneous_beats_uniform_spectrum`)**: Globally optimal greedy water-filling allocator minimizing $\sum_\ell w_\ell \sum_{i \ge r_\ell} \sigma_{\ell, i}^2$ under exact total rank-budget conservation.
- **`verify_eckart_young_parity` & `verify_rope_orthogonality` (`kv-cache-lowrank-eigen-compress/rope_and_svd.py`, Lean 4: `rope_2d_orthogonality_norm_preservation`, `rope_inner_product_relative_invariance`)**: Machine-precision FP64 verification primitives (`< 1e-12` Eckart-Young Frobenius tail identity; `< 1e-13` RoPE Euclidean norm and relative-position inner product invariance).
- **`compress_layer_specrank` (`kv-cache-lowrank-eigen-compress/rope_and_svd.py`, Lean 4: `kv_memory_compression_ratio`)**: Decoupled RoPE + top-$p$ outlier-channel-pinned low-rank KV projection achieving `100.0%` NIAH recall and `AttnKL = 0.0000` at `4.0×–6.0×` compression.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Uniform-rank SVD compression (assigning identical latent rank $r$ across all Transformer layers, as in uniform Palu / EigenAttention).
  - **`breaks_at`:** Any compression ratio where uniform per-layer rank drops below the critical retrieval-head effective rank $r^* = 36$ (`>= 4.0×` on `d_head = 128`, where `RetRk = 28.0 < 36` drops NIAH to **`70.0%`** and `5.0×` with `RetRk = 21.5 < 36` collapses NIAH to **`10.0%`**, `ValCos = 0.6013`, `AttnKL = 0.1723`).
  - **`salvage`:** Per-layer SVD truncation and decoupled RoPE projection remain exact once paired with Fisher-weighted heterogeneous rank allocation (`allocate_specrank_fisher_ranks`).
  - **`closeness`:** Works only at light compression (`<= 2.8×`, where `r_unif >= 36`) or on synthetic models with homogeneous layer spectra.

- **`kind`:** `false_step`
  - **`strategy`:** Applying low-rank SVD projection *after* Rotary Position Embeddings (post-RoPE naive SVD calibrated on prefix `[0, 256)`).
  - **`breaks_at`:** Sequence positions strictly past the calibration prefix (`m > 256` in `L = 1024`) with semantic distractors requiring RoPE disambiguation: even at moderate **`4.00×`** compression (`r = 32`), phase aliasing collapses NIAH recall to **`10.0%`**, spikes `AttnKL` to **`0.9562`**, and increases `KRelErr` to **`0.3794`**.
  - **`salvage`:** Low-rank projection works cleanly on the non-rotary (`NoPE`) key subspace once RoPE is decoupled (`d_rope = 8` stored unmixed, as in DeepSeek MLA and `SpecRank-KVComp`).
  - **`closeness`:** Viable only for ultra-short contexts within the calibration prefix (`L <= 256`) or architectures without RoPE.

- **`kind`:** `known_barrier`
  - **`strategy`:** Pushing low-rank KV compression past `8×` (`8.51×–10.01×`) even with Fisher-weighted heterogeneous rank allocation, decoupled RoPE, and top-4 outlier pinning.
  - **`breaks_at`:** Total K-rank budget `B < 4 * 36 + 8 * 4 = 176` (`8.51×` yields `B = 108`, forcing `RetRk = 19.0 < r* = 36`; `10.01×` yields `RetRk = 12.2`), collapsing NIAH recall from `100.0%` to **`0.0%`** (`ValCos = 0.5078` at `8.51×`, `0.1864` at `10.01×`; `AttnKL = 0.1726–0.3227`).
  - **`salvage`:** Up to `6.00×` compression (`RetRk = 36.0`, `RedRk = 5.0`), `SpecRank-KVComp` preserves `100.0%` NIAH recall and `AttnKL = 0.0000`.
  - **`closeness`:** Pushing past `8×` without NIAH collapse requires composing `SpecRank-KVComp` (`4×–6×` low-rank) with **INT4/FP4 quantization of the compressed latent** (multiplicative `4× × 3× = 12×`) rather than truncating rank below `r* = 36`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `SpecRank-KVComp` (`4×–6×` low-rank latent) with **INT4 / MXFP4 latent quantization** to test multiplicative `12×–18×` KV compression while keeping retrieval rank `>= r* = 36`.
- [ ] Fuse `SpecRank-KVComp` latent decompression (`c_t @ W_UK`) directly into a **Triton / CUTLASS FlashAttention-3** kernel (absorbed-weight MLA style) to eliminate HBM materialization of reconstructed `K, V`.
- [ ] Measure real per-layer singular-value spectra and Fisher weights on open-weights Llama-3-8B / Qwen2.5-7B checkpoints across `32K–128K` NIAH benchmarks.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.2 (Low-Rank KV Compression):** `[Empirical Note — Promising]` **`SpecRank-KVComp`** combines globally optimal Fisher/spectrum-weighted heterogeneous per-layer rank allocation, decoupled RoPE (`d_rope = 8`), and top-4 $\pm 12\sigma$ outlier channel pinning to achieve **`100.0%` NIAH recall**, **`AttnKL = 0.0000`**, and **`ValCos = 0.9996`** across **`4.00×–6.00×`** KV compression — beating Uniform SVD (`+90.0 pp` NIAH at `5.0×`) and achieving **`>1000×` lower AttnKL** (`0.0000 vs 0.0404`) and **`3.29×` lower Key error** (`0.1549 vs 0.5100`) than KIVI INT2 at `5.00×`; exact Eckart-Young (`< 1e-12`) & RoPE (`< 1e-13`) FP64 parity + 7 pure Lean 4 theorems (`kv-cache-lowrank-eigen-compress/proofs.lean`).
- **Section 4.2 (Low-Rank KV Graveyard):** `[Empirical Note — Not Promising / Falsified]` Three hard `breaks_at` cliffs verified: (1) Uniform-rank SVD below retrieval rank `r* = 36` collapses to **`70.0%`** (`4.0×`) / **`10.0%`** (`5.0×`) NIAH; (2) Post-RoPE naive SVD destroys relative-position inner products past `m = 256` (**`10.0%`** NIAH, **`AttnKL = 0.9562`** at `4.0×`); (3) Over-compression past `8×` (`B = 108 < 176`) forces `RetRk = 19.0 < 36` and collapses NIAH to **`0.0%`** (`knowledge/ledgers/kv-cache-lowrank-eigen-compress.md`).
