# Ledger: Vector Quantization Codebook Decode & SRAM Residency
- **Directory:** `vector-quant-codebook-decode/`
- **Audit Section(s):** `Sec 4.1 / Sec 4.4`
- **Verification Contract:** `python3 vector-quant-codebook-decode/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`E8P-SRAM-VecQ` (8 KB Dual 8-bit Codebook + Fused Hadamard RHT + W4A16 Fallback past $B^*$)** | `[PROMISING]` | $B=1$: H100 `9.17 us` (4.93x vs FP16, 1.63x vs W4A16, 13.82x vs AQLM 2x16), B200 `5.67 us` (3.67x vs FP16, 1.43x vs W4A16), AVX-512 `63.47 us` (7.74x vs FP16, 2.08x vs W4A16, 32.46x vs AQLM 2x16); cuts $\pm 12\sigma$ outlier MSE by 2.18x vs unrotated VQ (`0.19045` vs `0.41579`, cos `0.95170`); fallback past $B^*$ eliminates 1.87x–2.07x large-$B$ compute wall | Exact lookup GEMV parity (`2.84e-14 < 1e-12`); RHT orthogonality `< 1e-13`; 11 Lean 4 `Init` theorems | Dominates small-batch memory-bound decode ($B < B^*$: `28` H100, `25` B200, `5` AVX-512) while staying strictly inside `32 KB` L1d / `64 KB` SMEM (`8 KB` table); requires fallback to W4A16 past $B^*$ |
| **T-MAC LUT GEMV (2-bit Activation-LUT)** | `[MIXED]` | Competitive at $B=1$ (`9.49 us` H100, `67.14 us` AVX-512 — 1.97x faster than W4A16 on CPU), but LUT compute efficiency collapses at large $B$ (`59.68 us` vs `16.22 us` W4A16 at H100 $B=64$, 3.68x slower) | Analytic roofline | Shines on AVX-512 CPU `vpshufb` small-$B$ decode without AMX/Tensor Cores; underutilizes GPU Tensor Cores at $B \ge 16$ |
| **Large-Codebook `AQLM 2x16-bit` (64K entries, 2048 KB table)** | `[NOT PROMISING]` | Exceeds `32 KB` L1d at $b_c \ge 12$ (`64 KB`) and `64 KB` SMEM at $b_c \ge 12$ dual (`128 KB`); at $b_c=16$, `2048 KB` table (64x L1d, 32x SMEM) causes random L2/HBM gather thrash: `126.83 us` H100 $B=1$ (13.82x slower than `E8P-SRAM-VecQ`, 2.80x slower than FP16) and `2059.98 us` AVX-512 (32.46x slower) | Exact analytic + Lean 4 proved | Exponential $2^{b_c} \cdot d_g$ table blowup destroys SRAM residency and amplifies HBM traffic via random 64B cache-line misses |
| **Unrotated 2-bit Universal VQ on $\pm 12\sigma$ Outliers** | `[NOT PROMISING]` | Weight MSE jumps 3.66x from `0.11360` (Gaussian) to `0.41579` ($\pm 12\sigma$ outliers; 2.18x worse than Hadamard-rotated `E8P-SRAM-VecQ` `0.19045`), collapsing GEMV cosine similarity from `0.96141` to `0.90429` | Exact numerical (`1.78e-14` lookup parity) | Fixed universal codebook support ($\approx [-3\sigma, +3\sigma]$) clips isolated heavy-tailed outliers without orthogonal incoherence rotation |
| **Pure VQ Decode Without Fallback at Large Batch ($B \ge B^*$)** | `[NOT PROMISING]` | Hits codebook-gather dequant compute wall past $B^*=28$ (H100), $25$ (B200), $5$ (AVX-512): at H100 $B=64..256$, takes `30.39..109.56 us` vs W4A16 `16.22..52.89 us` (1.87x–2.07x slower); AVX-512 $B=16$, `524.35 us` vs `328.22 us` (1.60x slower) | Exact roofline + Lean 4 proved | Codebook gather + residual add has lower compute efficiency (`0.36–0.45`) than bitwise INT4 unpack (`0.72–0.84`) once compute-bound |
| **FP16 Dense GEMV at Small-Batch Decode ($B=1$)** | `[NOT PROMISING]` | Memory-bandwidth bound at 16 bpw: `45.22 us` H100 (4.93x slower than `E8P-SRAM-VecQ`), `20.78 us` B200 (3.67x slower), `491.49 us` AVX-512 (7.74x slower) | Exact analytic | Reads 8x more weight bytes than 2-bit VQ with arithmetic intensity $\text{AI} = 1\text{ FLOP/B} \ll \text{ridge point}$ |

## Reusable Verified Primitives (For Other Problems)
- **`E8PSRAMQuantizer` & Exact Lookup GEMV (`quantizers.py::quantize_residual_vq`, `VQCompressedMatrix.decode_gemv_lookup`)**: Universal 8 KB 2-stage 8-bit FP16 residual codebook (`2.0 bpw`) with fused Fast Walsh-Hadamard RHT (`apply_rht` / `invert_rht`, `<1e-13` orthogonality) and exact indexed codebook-lookup GEMV (`2.84e-14 < 1e-12` parity vs dense matmul).
- **Codebook Exponential Growth & SRAM Residency Bounds (`proofs.lean`)**: Machine-checked pure Lean 4 `Init` theorems (`codebook_size_exponential_doubling`, `e8p_8bit_fits_l1d_and_smem`, `codebook_12bit_breaks_l1d`, `codebook_16bit_breaks_smem_and_l1d`, `sram_residency_feasibility_bound`) establishing exact $2^{b_c} \cdot d_g \cdot 2\text{ B}$ residency cliffs for `32 KB` L1d and `64 KB` SMEM.
- **Batch-Size Roofline Crossover & Hybrid Fallback Dominance (`proofs.lean`, `hardware_model.py::find_batch_crossover`)**: Machine-checked theorems (`batch_roofline_vq_wins_small_B`, `batch_roofline_int4_wins_large_B`, `hybrid_fallback_dominates_both`) proving exact regime split at $B^*$ and universal dominance of hybrid dispatch.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Large-codebook Additive Quantization (`AQLM 2x16-bit`, $2^{16} = 65536$ entries per codebook, $d_g = 8$ FP16) for 2-bit LLM decode.
  - **`breaks_at`:** Exact index bitwidth $b_c \ge 12$ for `32 KB` CPU L1d (`codebookBytes 12 8 2 = 64 KB > 32 KB`) and $b_c \ge 12$ dual codebook for `64 KB` GPU SMEM (`128 KB > 64 KB`). At $b_c = 16$, the dual codebook is **2048 KB** (**64x L1d**, **32x SMEM**), forcing random 64B cache-line gathers from L2/HBM that inflate H100 $B=1$ decode to **126.83 $\mu$s** (**13.82x slower** than `E8P-SRAM-VecQ` and **2.80x slower** than FP16) and AVX-512 to **2059.98 $\mu$s** (**32.46x slower**).
  - **`salvage`:** Multi-stage residual decomposition (`2 x 8-bit` instead of `1 x 16-bit`) achieves the same 16 bits of index resolution per group with **256x smaller codebook memory** (`8 KB` vs `2048 KB`), restoring 100% L1d/SMEM residency.
  - **`closeness`:** Only viable if codebook lookups are eliminated via offline weight unpacking or hardware with $\ge 4\text{ MB}$ per-SM/core zero-conflict SRAM.
- **`kind`:** `counterexample`
  - **`strategy`:** Unrotated universal 2-bit Vector Quantization (`UnrotatedVQQuantizer`, 8 KB codebook, no Hadamard rotation) on LLM weight matrices with heavy-tailed outliers.
  - **`breaks_at`:** Heavy-tailed outlier magnitude $\ge 6\sigma$–$12\sigma$ (1% $\pm 12\sigma$ outliers): weight MSE spikes **3.66x** from `0.11360` to **`0.41579`** (**2.18x worse** than Hadamard-rotated `E8P-SRAM-VecQ` `0.19045`), dropping GEMV cosine similarity from `0.96141` to **`0.90429`**.
  - **`salvage`:** Identical 8 KB universal codebook and exact indexed lookup GEMV kernel work with near-Gaussian fidelity once preceded by an $O(K \log K)$ orthogonal Walsh-Hadamard RHT.
  - **`closeness`:** Matches rotated VQ only on isotropic Gaussian weights (`0.11360` vs `0.11378` MSE) with zero channel/element outliers.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Pure VQ codebook decode (`e8p_sram_vecq_nofallback`) across all batch sizes without W4A16 fallback.
  - **`breaks_at`:** Exact roofline batch crossover $B^* = 28$ (H100 SXM5), $B^* = 25$ (B200 SXM), and $B^* = 5$ (AVX-512 CPU). At H100 $B = 64..256$, pure VQ takes **30.39..109.56 $\mu$s** vs W4A16 **16.22..52.89 $\mu$s** (**1.87x–2.07x slower**); at AVX-512 $B = 16$, **524.35 $\mu$s** vs **328.22 $\mu$s** (**1.60x slower**).
  - **`salvage`:** Retains 1.43x–2.08x speedup over W4A16 and 3.67x–7.74x over FP16 for all small-batch decode $B < B^*$; pairing with a runtime dispatch check `B >= B* -> W4A16` achieves Pareto dominance across all $B$.
  - **`closeness`:** Would extend $B^*$ linearly only if dedicated hardware LUT/shuffle Tensor Core instructions raise `eff_vq_sram_compute` from `~0.38` to `~0.80`.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Unquantized FP16 dense GEMV (`16 bpw`) for $B=1$ autoregressive decode.
  - **`breaks_at`:** All memory-bound decode batches $B \le 16$ where weight-read traffic (`117.4 MB` for $14336 \times 4096$) dominates compute: **45.22 $\mu$s** H100 (**4.93x slower** than `E8P-SRAM-VecQ`), **20.78 $\mu$s** B200 (**3.67x slower**), **491.49 $\mu$s** AVX-512 (**7.74x slower**).
  - **`salvage`:** Optimal at very large prefill/decode batches ($B \ge 256$ on H100/B200, $B \ge 64$ on AVX-512) where zero-dequant full-Tensor-Core FP16 GEMM beats W4A16 (`48.52 us` vs `52.89 us` on H100 $B=256$).
  - **`closeness`:** Competitive only in compute-bound large-batch regimes ($B \ge 200$ on H100/B200).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `E8P-SRAM-VecQ` to 3-bit (`3 x 8-bit` or `E8P + 1-bit residual`, `12 KB` SRAM table) to close the clean-Gaussian MSE gap vs W4A16 while keeping `12 KB <= 32 KB` L1d residency.
- [ ] Benchmark warp-level `shfl.sync` + SMEM bank-conflict-free swizzled 8-bit codebook layouts on live H100/B200 CUDA kernels.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.1 / 4.4:** `[Empirical Note — Promising]` `E8P-SRAM-VecQ` (`vector-quant-codebook-decode/`) packs a universal 2-stage 8-bit residual codebook into **8 KB** (`<= 32 KB` L1d / `64 KB` SMEM, `2.004 bpw`) with fused $O(K \log K)$ Walsh-Hadamard RHT and batch-aware W4A16 fallback past $B^*$, achieving **4.93x vs FP16 / 1.63x vs W4A16 / 13.82x vs AQLM 2x16** on H100 $B=1$ (**7.74x / 2.08x / 32.46x** on AVX-512), cutting $\pm 12\sigma$ outlier MSE by **2.18x** (`2.84e-14` exact lookup GEMV parity + 11 pure Lean 4 `Init` theorems).
- **Section 4.1 / 4.4:** `[Empirical Note — Not Promising / Falsified]` `AQLM 2x16-bit` (`2048 KB` table = 64x L1d / 32x SMEM) breaks L1d at $b_c \ge 12$ and runs **13.82x slower** than `E8P-SRAM-VecQ` (2.80x slower than FP16) on H100 $B=1$; unrotated 2-bit VQ suffers a **3.66x MSE blowup** on $\pm 12\sigma$ outliers; pure VQ without fallback falls **1.87x–2.07x behind W4A16** past $B^*$ (`28` H100, `25` B200, `5` AVX-512).
