# Mathematical Proofs & Lean 4.36.0 Verification Map (`zero-bubble-dualpipe-fp4-pp/`)

Every theorem below is machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, `0 sorry`, `0` custom axioms) in `zero-bubble-dualpipe-fp4-pp/proofs.lean` and verified via `/usr/bin/lean zero-bubble-dualpipe-fp4-pp/proofs.lean`.

## Theorem 1 — Exact 1F1B Makespan Decomposition (`onef1b_makespan_decomposition`)
For $P \ge 1$ pipeline stages, $M$ microbatches, and per-stage compute durations $(T_F, T_B, T_W)$, standard unidirectional 1F1B with coupled $B+W$ incurs $(P-1)(T_F + T_B)$ pipeline bubble cycles:
$$T_{\text{1F1B}} = M(T_F + T_B + T_W) + (P-1)(T_F + T_B).$$

## Theorem 2 — Bidirectional DualPipe Zero-Bubble Strict Reduction (`dualpipe_zb_strictly_beats_1f1b`)
Decoupling backward-weight ($W$) from backward-input ($B$) and deferring $W$ into pipeline warmup/cooldown bubbles reduces bubble cycles to $(P-1)(T_F + T_B - T_W)$, which is strictly smaller than 1F1B for all $P \ge 2$ and $T_W \ge 1$.

## Theorem 3 — Exact MXFP4-16 Compression Ratio (`mxfp4_16_exact_compression_ratio`)
MXFP4-16 (16 FP4-E2M1 elements + 1 shared 8-bit UE4M3 micro-scale) requires $16 \times 4 + 8 = 72$ bits per 16 elements ($4.5$ bits/elem), versus $256$ bits per 16 elements for BF16 ($16$ bits/elem). This yields an exact compression ratio of $256 / 72 = 32 / 9 \approx 3.5556\times > 3.55\times$.

## Theorem 4 — Exact FP8-E4M3 Compression Ratio (`fp8_exact_2x_compression`)
FP8-E4M3 requires $128$ bits per 16 elements, achieving an exact $2\times$ activation memory reduction vs. BF16 ($256$ bits per 16 elements).

## Theorem 5 — Strict Activation HBM Tier Ordering (`activation_hbm_tier_strict_order`)
For any positive number of concurrent in-flight microbatches $K \ge 1$, per-rank stored activation bits strictly satisfy:
$$K \cdot 18\;(\text{RECOMPUTE\_FP4}) < K \cdot 32\;(\text{RECOMPUTE\_ALL}) < K \cdot 72\;(\text{MXFP4}) < K \cdot 128\;(\text{FP8}) < K \cdot 256\;(\text{BF16}).$$

## Theorem 6 — V-Shape DualPipe Weight-Sharing Savings (`vshape_weight_sharing_halves_static_hbm`)
Naive bidirectional DualPipe duplicates stage weights ($2 W_{\text{stage}}$) across opposing streams. V-shape weight sharing (`DualPipe-FP4-Pareto`, `weight_mult = 1.0`) combined with FP4/FP8 activation tiering ($A_{\text{FP4}} < A_{\text{BF16}}$) strictly satisfies $W_{\text{stage}} + A_{\text{FP4}} < 2 W_{\text{stage}} + A_{\text{BF16}}$.

## Theorem 7 — P2P Quantization Restores Comm-Hiding at 100K-GPU `PP=64` (`p2p_mxfp4_restores_comm_hiding`)
In the deep inter-rail InfiniBand regime (`PP=64`, $T_F = 2.50\text{ ms}$, $T_{\text{p2p}}^{\text{BF16}} = 2.80\text{ ms} > T_F$), unquantized BF16 P2P breaks compute-hiding and inflates pipeline bubbles (Dead End D3). Quantizing P2P activation payloads to MXFP4-16 reduces $T_{\text{p2p}}$ to $1.09\text{ ms} \le T_F$, restoring full communication hiding.

## Theorem 8 — Dead End D2 (`Recompute-All DualPipe`) Strict $\ge 33\%$ Compute Inflation (`recompute_all_compute_inflation`)
Recomputing the full forward pass during every backward step replaces $T_B$ with $T_B + T_F$. When $T_F = T_B = T_W = T$, total work inflates from $3MT$ to $4MT$ (exact $4/3\times$, $+33.33\%$), imposing an insurmountable $25\%$ minimum effective overhead floor even with zero pipeline bubbles.

## Theorem 9 — Slack-Absorbed Selective Recomputation Zero Makespan Penalty (`slack_absorbed_recompute_zero_penalty`)
Whenever per-stage selective recomputation latency $\Delta \le S_{\text{slack}}$ (available $W$-deferral bubble slack), `SlackAbsorb-100K-CoOpt` incurs zero additional makespan penalty: $\max(T_{\text{base}}, T_{\text{base}} - S_{\text{slack}} + \Delta) \le T_{\text{base}}$.

## Theorem 10 — 102,400-GPU Cluster Factorizations & Pareto Dominance (`cluster_100k_factorizations_and_pareto`)
Verifies exact 100K-scale cluster factorizations ($8 \times 16 \times 800 = 8 \times 32 \times 400 = 8 \times 64 \times 200 = 102{,}400$) and simultaneous Pareto dominance of `DualPipe-FP4-Pareto` over `1F1B-BF16` on both peak HBM (`72.50 GB < 128.00 GB`) and effective overhead (`4.86% < 15.12%`).
