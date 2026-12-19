# Falsification Graveyard: Rejected Naive FP8 FlashAttention Designs

Every rejected design below was empirically tested in `sim.py` and verified in `verify.py` / `test_flash_fp8.py`. Do not revive these approaches without changing their exact `breaks_at` mechanism.

---

## 1. Unscaled Naive FP8-E4M3FN FlashAttention (`naive_e4m3`, scale = `1.0`)
- **`kind`:** `regime_inversion`
- **`strategy`:** Cast $Q, K, V$ and online softmax probabilities $\tilde{P}_{ij}$ directly to `FP8-E4M3FN` without per-block exponent rescaling.
- **`breaks_at`:** Breaks immediately once attention logits become sharp ($\sigma \ge 8$ channel outliers + attention sinks): `P` underflow spikes to **`88.91%`** at $8\sigma$ (`RelL2 = 0.1065`, `19.45 dB`), **`89.12%`** at $12\sigma$ (`RelL2 = 0.3001`, `10.45 dB`), and **`89.22%`** at $16\sigma$ (`RelL2 = 0.3865`, `8.26 dB`) — **4.54x** higher output L2 error than `BlockFP8-FlashSched` at $12\sigma$ (`0.0661`, `23.60 dB`).
- **`salvage`:** Works only on isotropic $\sigma=1$ Gaussian inputs (`28.41 dB` SQNR, `0.00%` P underflow).
- **`closeness`:** Requires both incoherent FWHT outlier smoothing and per-tile adaptive E4M3/E5M2 exponent scaling on $\tilde{P}_{ij}$.

## 2. Global Tensor-Wise FP8-E4M3 Scaling (`tensor_fp8`)
- **`kind`:** `counterexample`
- **`strategy`:** Maintain a single global FP32 scale per tensor ($Q, K, V, P$) to avoid per-block scale reductions inside the FlashAttention inner loop.
- **`breaks_at`:** Persistent $\pm 12\sigma\text{--}16\sigma$ outlier channels inflate the global $Q/K$ scale across all tokens, while the attention sink token pins the global $P$ scale to `1.0 / 448.0`, flushing non-sink tile probabilities below `2^-9 / 448 = 4.36e-6`. At $12\sigma$, error degrades to **`RelL2 = 0.1742` (`15.18 dB` SQNR, `89.05%` P UF)** and at $16\sigma$ collapses to **`RelL2 = 0.3210` (`9.87 dB` SQNR)** — **2.64x** and **2.40x** worse than `BlockFP8-FlashSched`.
- **`salvage`:** Single-scale FP8 works on smooth, outlier-free layers without attention sinks (`28.09 dB` at $\sigma=1$).
- **`closeness`:** Per-tile FP32/E8M0 scaling (`4 bytes / 16,384 elems = 0.002` bits/elem) isolates outliers and sink tiles at negligible bandwidth cost (`1.9995x` vs `2.000x` HBM reduction).

## 3. Lockstep (Non-Overlapped) Warp-Group FP8 Scheduling (`fp8_lockstep`)
- **`kind`:** `overhead_exceeds_gain`
- **`strategy`:** Execute FP8 WGMMA (`QK^T`, `PV`) and Softmax + online block quantization sequentially within the same warp-group without Ping-Pong warp-specialization.
- **`breaks_at`:** Serializing `t_mma_fp8 + t_sfu + t_quant` forfeits `~48%` of peak throughput on H100-SXM5 (`859.26` vs `1685.53` TFLOPS at 64K — **`1.962x` slower** than `BlockFP8-FlashSched`, barely matching BF16 Ping-Pong `846.51` TFLOPS!). Worse, on Blackwell B200-SXM (`4500` FP8 TFLOPS, unchanged `16` SFU ops/cycle/SM), lockstep FP8 (**`1352.16` TFLOPS** at 64K) is actually **29.7% slower than BF16 Ping-Pong (`1923.96` TFLOPS)**!
- **`salvage`:** Simpler register allocation than Ping-Pong warp-specialization.
- **`closeness`:** Ping-Pong warp-specialization (proved in Lean 4 Theorems 5–7) hides 100% of `t_sfu + t_quant` on H100 and recovers **`1.536x`** over lockstep on B200 (`2076.61` TFLOPS).

## 4. Uniform FP8-E5M2 Across $Q, K, V$ and $P$ (`block_e5m2_uniform`)
- **`kind`:** `known_barrier`
- **`strategy`:** Use `FP8-E5M2` everywhere (instead of E4M3 for $Q, K, V$ + adaptive E4M3/E5M2 for $P$) to simplify kernel format selection and avoid dynamic range checks.
- **`breaks_at`:** Sacrificing 1 mantissa bit (`2` vs `3` bits) on $Q$ and $K$ injects severe dot-product logit noise before `exp()`, causing catastrophic softmax amplification: SQNR drops `-6.05 dB` even at $\sigma=1$ (`22.50` vs `28.55 dB`), collapses to **`4.94 dB` (`RelL2 = 0.5659`)** at $12\sigma$ (**`-18.66 dB` worse** than `BlockFP8-FlashSched`), and **`3.28 dB` (`RelL2 = 0.6856`)** at $16\sigma$.
- **`salvage`:** E5M2's 5-bit exponent (`9.57` decades) is strictly beneficial *only* as an adaptive fallback for high-dynamic-range softmax probability tiles $\tilde{P}_{ij}$ (and backward $dP$ tiles).
- **`closeness`:** Never use E5M2 on $Q$ or $K$; keep $Q, K, V$ in block-scaled E4M3 + FWHT and restrict E5M2 to adaptive $P$ tiles whose intra-tile range exceeds `229,376` (`5.36` decades).
