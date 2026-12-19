# Ledger: Zero-Overhead DP-SGD via Fused Ghost-Clipping & Microbatch-LoRA
- **Directory:** `zero-overhead-dp-sgd-ghost-clip/`
- **Audit Section(s):** Wave 30 — Privacy-Preserving Training & Memory-Optimal DP-SGD
- **Verification Contract:** `python3 zero-overhead-dp-sgd-ghost-clip/verify.py` (`PASS`)
- **Last Updated:** Wave 30 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `FusedGhostClip-AdaptiveNorm`** | `[PROMISING]` | **512x** single-layer / **65,536x** 7B-stack HBM reduction at $T=128, B=64$ (512.0 GB $\to$ 8.0 MB); auto-switches to direct mode at $2T^2 \ge d_{\text{out}} d_{\text{in}}$ | Exact FP64 (`max_abs_err = 2.78e-17`) | Eliminates $O(B d_{\text{out}} d_{\text{in}})$ materialization; exact Gram identity $\|U_i^T X_i\|_F^2 = \langle X_i X_i^T, U_i U_i^T \rangle_F$ |
| **Algo 2: `Microbatch-LoRA-GhostDP` + `ExactRDP`** | `[PROMISING]` | **1,048,576x** HBM reduction vs F1 at $T=128$ (0.50 MB) and **1,024x** vs F2 at $T=2048$ (2.00 MB); **64.38x** lower noise variance than F4 at $\varepsilon=3.0, \delta=10^{-5}$ | Exact FP64 (`max_abs_err = 1.39e-17`) | Decouples peak HBM from logical batch $B=Km$; adaptive crossover prevents $O(BT^2)$ blowup at long $T$ |
| **F1: Naive Per-Sample Materialization DP-SGD** | `[NOT PROMISING]` | **512.0 GB** extra HBM at $B=64, d=4096, L=32$ (4.0 GB/layer; exceeds 80 GB HBM3e by $6.4\times$) | Exact reference | Hardware HBM wall; OOMs at $B \ge 10$ on 80 GB GPU |
| **F2: Unbounded Sequence Ghost Gram** | `[NOT PROMISING]` | **64x** per-sample / **1,024x** total memory blowup vs Algo 2 at $T=2048, r=16, d=4096$ (2.00 GB vs 2.00 MB) | Exact | Regime inversion whenever $2T^2 > r(d_{\text{in}} + d_{\text{out}})$ ($T \ge 257$) |
| **F3: Per-Microbatch Noise Injection** | `[NOT PROMISING]` | **16.12x** empirical (**16.0x** exact) noise variance blowup at $K=16$ microbatches | Exact variance blowup | Summing $K$ independent noise draws multiplies variance by $K$ |
| **F4: Strong-Composition Accounting (DRV10)** | `[NOT PROMISING]` | $\varepsilon = 51{,}491.42$ vs exact RDP $6.72$ at $\sigma=1.0, q=0.01, S=10^4$; requires $\sigma=13.36$ vs $1.66$ for $\varepsilon=3.0$ (**64.38x** variance tax) | Loose bound | Misses quadratic $O(q^2/\sigma^2)$ Poisson subsampling amplification |

## Reusable Verified Primitives (For Other Problems)
- **`AdaptiveGhostNormCrossover`**: Exact memory crossover predicate `2 * T^2 < d_out * d_in` (full-rank) and `2 * T^2 < r * (d_in + d_out)` (LoRA) paired with fused scaled-backprop GEMM (`sum_i (c_i U_i)^T X_i`). Lives in `zero-overhead-dp-sgd-ghost-clip/simulator.py` (`fused_ghost_clip_step`, `microbatch_lora_ghost_dp`) and machine-checked in `proofs.lean` (`ghost_norm_rank1_identity`, `ghost_memory_strict_reduction`, `clipped_gradient_fused_scale_invariance`).
- **`ZeroDriftVirtualBatchDP`**: Exact microbatch-partitioned clipping accumulation ($B = K \cdot m$) with single logical-step Gaussian noise injection, decoupling peak HBM from logical batch size $B$. Lives in `simulator.py` (`microbatch_lora_ghost_dp`) and `proofs.lean` (`microbatch_partition_sum_invariance`, `microbatch_peak_memory_decoupling`).
- **`ExactPoissonSubsampledRDP`**: Log-sum-exp integer-order Poisson-subsampled Gaussian RDP accountant (`rdp_subsampled_gaussian_int_order`, `compute_exact_subsampled_rdp_epsilon`) with optimal Balle et al. (2020) $(\varepsilon, \delta)$ conversion and binary-search noise solver (`solve_sigma_for_target_epsilon`). Lives in `simulator.py` and `proofs.lean` (`rdp_subsampling_quadratic_amplification`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** F1 — Standard Opacus-style per-sample gradient materialization (`(B, d_out, d_in)` per linear projection).
  - **`breaks_at`:** $B \ge 10$ on an 80 GB HBM3e GPU for a 7B/8B 32-layer stack ($d=4096$, 4 projections/layer: $B=64$ requires $512.0\text{ GB}$).
  - **`salvage`:** Serves as the exact FP64 mathematical reference for unit-testing fused/ghost DP-SGD kernels on small shapes.
  - **`closeness`:** Only viable for tiny models ($d \le 512$) or $B \le 4$ with immediate per-layer deallocation.
- **`kind`:** `regime_inversion`
  - **`strategy`:** F2 — Unconditionally computing $T \times T$ Ghost Gram matrices ($X_i X_i^T, U_i U_i^T$) at arbitrary sequence lengths $T$ without adaptive crossover.
  - **`breaks_at`:** $2 T^2 > r(d_{\text{in}} + d_{\text{out}})$ for LoRA ($T \ge 257$ at $r=16, d=4096$) and $2 T^2 > d_{\text{out}} d_{\text{in}}$ for full-rank ($T \ge 2897$ at $d=4096$). At $T=2048, B=64$, consumes $2.00\text{ GB}$/layer ($64\times$ per-sample / $1{,}024\times$ total blowup vs `Microbatch-LoRA-GhostDP`).
  - **`salvage`:** Ghost Gram remains optimal and exact for $T \le 256$ (LoRA) and $T \le 2896$ (full-rank); switching at the exact analytical threshold recovers strict Pareto dominance across all $T$.
  - **`closeness`:** Works cleanly for short-context classification/instruction tuning ($T \le 256$).
- **`kind`:** `false_step`
  - **`strategy`:** F3 — Adding independent $\mathcal{N}(0, \sigma^2 C^2 I)$ DP noise to each microbatch of size $m$ during virtual batching ($B = K m$).
  - **`breaks_at`:** $K = B / m \ge 2$; at $K=16$, inflates logical-step gradient noise variance by $16.0\times$ exact ($16.12\times$ empirical), reducing SNR by $4\times$.
  - **`salvage`:** Microbatch clipping and gradient accumulation remain exact; simply defer noise injection until the final microbatch of the logical step.
  - **`closeness`:** Only equivalent when $K = 1$ (no microbatching) or if per-microbatch noise is scaled by $1/\sqrt{K}$ (which still wastes $K\times$ RNG calls).
- **`kind`:** `gap`
  - **`strategy`:** F4 — Using Dwork-Rothblum-Vadhan Strong Composition with linear subsampling amplification instead of Poisson-subsampled RDP.
  - **`breaks_at`:** Multi-step subsampled training ($S \ge 1{,}000, q \le 0.05$): at $q=0.01, S=10{,}000, \delta=10^{-5}$, requires $\sigma=13.3567$ vs $1.6647$ for $\varepsilon=3.0$ ($64.38\times$ noise variance tax).
  - **`salvage`:** Closed-form upper bound useful only for single-step sanity checks ($S=1, q=1$).
  - **`closeness`:** Only competitive at $S=1$ or $q=1$ without subsampling amplification.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `FusedGhostClip-AdaptiveNorm` to fused FP8/BF16 Tensor Core Triton kernels with stochastic rounding error bounds for per-sample norm accumulation.
- [ ] Compose `Microbatch-LoRA-GhostDP` with Multi-Tenant Batched SGMV LoRA serving/training to enable per-tenant differential privacy isolation.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 30 (Memory-Optimal DP-SGD):** `[Empirical Note — Promising]` `FusedGhostClip-AdaptiveNorm` and `Microbatch-LoRA-GhostDP` with exact Poisson-subsampled RDP eliminate the $O(B d^2)$ per-sample gradient HBM wall with exact FP64 parity (`max_abs_err <= 2.78e-17`), reducing 7B-stack workspace from 512 GB to 0.5–8.0 MB (`65,536x–1,048,576x`), preventing the $T \ge 257$ Ghost Gram regime inversion (`1,024x` savings at $T=2048$), and cutting required DP noise variance by `64.38x` vs Strong Composition (`zero-overhead-dp-sgd-ghost-clip/`, 12 Lean 4.36.0 theorems).
