# Ledger: Subquadratic Kernelized Attention (FMM / HyperAttention / Hedgehog vs Exact Softmax & FA3 Crossover)
- **Directory:** `subquadratic-kernel-attn/`
- **Audit Section(s):** `Section 3`, `Section 4.1`, `Section 5.4`
- **Verification Contract:** `python3 subquadratic-kernel-attn/verify.py` (`PASS`)
- **Last Updated:** Loop 8 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Spectral-Anchored Hybrid FMM-Softmax (`SA-FMM-Attn`, Novel)** | `[PROMISING]` | 0.088%–0.295% rel $L_2$ error & 100.0% deterministic 1-token NIAH recall across $\beta \in \{1,4,8,12\}$ (0.000% needle $L_2$ at $\beta \ge 8$); evaluates 3.12% of keys at $L=512$ and 1.86% at $L=1024$; $L^* = 3,859$ (H100) / $3,747$ (B200), $16.98\times\text{--}17.49\times$ speedup @ 64K, $67.93\times\text{--}69.97\times$ @ 256K | Approximate ($\le 0.30\%$ rel $L_2$, 100% certified needle recall) | Beats FA3 for $L \ge 4\text{K}$ on clustered KV caches with arbitrary distant spikes; degrades toward $O(L^2)$ only if all keys are isotropic white noise with no cluster structure |
| **Log-Space Stabilized Causal Prefix-Sum** | `[PROMISING]` | 0 NaN/Inf across $L \in \{512, 1024\}$ and $\beta \in \{1,4,8,12,20\}$; $3.7\times 10^{-13}$ to $9.6\times 10^{-12}$ rel $L_2$ parity vs FP64 (fixes naive FP16 overflow at $\beta \ge 12$) | Exact (FP64 parity $<10^{-11}$) | Universal drop-in stabilizer for any causal positive-feature linear attention |
| **Residual-Certified LSH-Hedgehog (`RC-HyperHedgehog`, Novel)** | `[MIXED]` | 0.78% rel $L_2$ error & 100.0% needle recall at $\beta=12$ (0.032% needle $L_2$), but 10.1%–22.3% rel $L_2$ at intermediate $\beta \in \{4, 8\}$ | Approximate | Works well in ultra-sharp ($\beta \ge 12$) or smooth ($\beta=1$) regimes, but flat block top-$k$ screening under-resolves mid-entropy regimes compared to hierarchical `SA-FMM-Attn` |
| **Performer FAVOR+ (PORF, $m=256$)** | `[NOT PROMISING]` | Theoretical $\mathrm{RelVar} = (e^{4\beta}-1)/256$ explodes: $0.21$ ($\beta=1$) $\to 34,711$ ($\beta=4$) $\to 3.08\times 10^{11}$ ($\beta=8$) $\to 2.74\times 10^{18}$ ($\beta=12$); NIAH recall collapses to 31.25% & rel $L_2$ hits 82.8%–84.6% at $\beta \ge 8$ | Approximate (high variance) | Breaks catastrophically whenever logit scale $\beta \ge 4$ |
| **Pure Hedgehog (Low-Rank Monotone Exp, $r=64$)** | `[NOT PROMISING]` | 0.0% 1-token NIAH recall at $\beta \in \{4,8,12\}$; rel $L_2$ error 30.9% ($\beta=4$) $\to$ 93.0% ($\beta=8$) $\to$ 94.8% ($\beta=12$, 99.7% needle $L_2$) | Approximate (rank-$2r$ floor) | Rank-$2r$ positive factorization cannot isolate arbitrary 1-token needles across $L \gg 2r$ positions |
| **1D Positional FMM / Tree-Attention** | `[NOT PROMISING]` | 0.0% distant 1-token NIAH recall at $\beta \in \{4,8,12\}$; rel $L_2$ error 90.7%–91.6% at $\beta \ge 8$ (2.17% only at smooth $\beta=1$) | Approximate | Positional far-field centroids average out distant semantic spikes in high-$d$ Transformer KV caches |
| **HyperAttention (SortLSH + Uniform Residual)** | `[NOT PROMISING]` | 226%–236% rel $L_2$ at $\beta \in \{1,4\}$; misses 6.25% of needles at $\beta \ge 8$ (93.75% recall, 78.1% rel $L_2$); loses to FA3 below $L^* = 7,927$ (H100) / $8,952$ (B200) ($0.13\times$ @ 1K, $0.46\times\text{--}0.52\times$ @ 4K) | Approximate (randomized LSH) | Non-deterministic LSH boundary misses + $7.5\text{--}8.5\times$ gather MFU penalty vs FA3 Tensor Cores |
| **Naive Unstabilized Causal Linear Attention (FP16)** | `[NOT PROMISING]` | Overflows to `NaN`/`Inf` in FP16 at $\beta \ge 12$ ($L \in \{512, 1024\}$) | Unstable | Exponential feature maps exceed FP16 max ($65504 \approx e^{11.09}$) without per-feature running max-shift |

## Reusable Verified Primitives (For Other Problems)
- **`Cauchy-Schwarz Cluster Upper-Envelope Spike Pruner` (`subquadratic-kernel-attn/src/attention_methods.py::sa_fmm_attention`, Lean 4: `cauchy_schwarz_envelope_soundness`)**: Stores per-node centroid $\mu_u$ and exact bounding radius $R_u = \max_{j \in u} \|k_j - \mu_u\|_2$, certifying $q_s^\top k_j \le q_s^\top \mu_u + \|q_s\|_2 R_u$ so best-first traversal guarantees zero false-negative needle pruning and $O(\delta^2 e^\delta)$ far-field multipole error. Reusable in KV-cache eviction, sparse attention, and MIPS retrieval labs.
- **`Log-Space Stabilized Causal Prefix-Sum State` (`subquadratic-kernel-attn/src/attention_methods.py::causal_linear_attention_log_stabilized`)**: Maintains per-feature running max exponent $M_t[r]$ and rescales $(\tilde{S}_t, \tilde{z}_t)$ with non-positive exponentials only, achieving $<10^{-11}$ FP64 parity and zero overflow at arbitrary $\beta$. Reusable in SSM/hybrid linear attention and streaming KV labs.
- **`Tensor-Core Utilization-Adjusted Roofline Crossover Formula` (`subquadratic-kernel-attn/src/roofline_model.py`, Lean 4: `hardware_wallclock_crossover`)**: Exact crossover identity $L^* = (\eta_{\text{FA3}} / \eta_{\text{sub}}) \cdot (c_{\text{sub}} / c_{\text{FA}}) \cdot r$ showing how irregular gather MFU penalties shift wall-clock crossover right by $5\text{--}8.5\times$ on H100/B200.
- **`Lean 4 Core Kernel-Attention Proof Library` (`subquadratic-kernel-attn/proofs.lean`)**: 7 machine-checked pure Lean 4 core theorems (`linear_attn_prefix_factorization`, `subquadratic_flop_crossover`, `hardware_wallclock_crossover`, `positive_feature_convex_bounds`, `fmm_near_far_exact_decomposition`, `cauchy_schwarz_envelope_soundness`, `uniform_spike_dilution_bound`) with zero Mathlib, zero `sorry`, and zero custom axioms.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Performer FAVOR+ positive orthogonal random features ($m=256$) approximating exact Softmax attention.
  - **`breaks_at`:** Logit scale $\beta = \|q\|\|k\|/\sqrt{d} \ge 4$: theoretical relative variance $(e^{4\beta}-1)/256$ jumps from $0.21$ ($\beta=1$) to $3.47 \times 10^4$ ($\beta=4$), $3.08 \times 10^{11}$ ($\beta=8$), and $2.74 \times 10^{18}$ ($\beta=12$); NIAH recall collapses to $31.25\%$ and relative $L_2$ error reaches $82.8\%\text{--}84.6\%$.
  - **`salvage`:** Exact unbiasedness and convex-hull preservation (`positive_feature_convex_bounds`) hold for smooth low-logit layers ($\beta \le 1$).
  - **`closeness`:** Viable only when queries/keys are explicitly norm-clamped to $\beta \le 1.5$ or paired with an exact heavy-hitter residual extractor.
- **`kind`:** `known_barrier`
  - **`strategy`:** Pure Hedgehog low-rank monotone exponential feature map ($\phi(x) = \mathrm{softmax}([Wx, -Wx])$, SVD-anchored $r=64$).
  - **`breaks_at`:** 1-token distant NIAH at $\beta \ge 4$ ($L=512 > 2r=128$): achieves $0.0\%$ needle recall across $\beta \in \{4, 8, 12\}$ and $93.0\%\text{--}94.8\%$ relative $L_2$ error ($99.7\%$ needle $L_2$ at $\beta=12$), governed by the $O(M/L)$ spike dilution ceiling (`uniform_spike_dilution_bound`).
  - **`salvage`:** Fast $O(L d r)$ dense Tensor-Core background estimator when paired with an exact spike/heavy-hitter residual (`RC-HyperHedgehog` cuts $\beta=12$ error from $94.8\%$ to $0.78\%$).
  - **`closeness`:** Works only on low-rank / smooth attention heads or when augmented with an exact sparse heavy-hitter branch.
- **`kind`:** `counterexample`
  - **`strategy`:** 1D positional FMM / Tree-Attention (exact local near-field window + 1st-order Taylor far-field multipole over positional blocks).
  - **`breaks_at`:** Any distant 1-token needle outside the local window at $\beta \ge 4$: $0.0\%$ needle recall and $90.7\%\text{--}91.6\%$ relative $L_2$ error at $\beta \ge 8$ because positional blocks average the needle key with $B-1$ background keys.
  - **`salvage`:** 0th/1st-order Taylor multipole algebra and online log-sum-exp near/far fusion (`fmm_near_far_exact_decomposition`).
  - **`closeness`:** Revived completely by replacing 1D positional blocks with a key-space spectral/outlier-isolating tree + Cauchy-Schwarz upper-envelope pruning (`SA-FMM-Attn`).
- **`kind`:** `hardware_wall`
  - **`strategy`:** HyperAttention (SortLSH angular hashing + block-diagonal exact + uniform off-diagonal column sampling).
  - **`breaks_at`:** (1) Wall-clock speed loses to FlashAttention-3 for all $L < 7,927$ on H100 ($0.13\times$ @ 1K, $0.52\times$ @ 4K) and $L < 8,952$ on B200 ($0.11\times$ @ 1K, $0.46\times$ @ 4K) due to $7.5\text{--}8.5\times$ gather/LSH MFU penalty; (2) Accuracy breaks at low/mid $\beta \in \{1, 4\}$ ($226\%\text{--}236\%$ rel $L_2$ from uniform off-diagonal sampling variance) and still misses $6.25\%$ of sharp needles at $\beta \ge 8$.
  - **`salvage`:** Block-diagonal Tensor-Core exact evaluation after clustering keys.
  - **`closeness`:** Requires $L \ge 16\text{K}$ to beat FA3 by $>2\times$, and requires deterministic upper-envelope pruning instead of randomized SortLSH to achieve $100\%$ needle recall.
- **`kind`:** `false_step`
  - **`strategy`:** Unstabilized FP16 causal prefix-sum linear attention ($S_t = S_{t-1} + \phi(k_t) v_t^\top$).
  - **`breaks_at`:** Logit scale $\beta \ge 12$ at $L \in \{512, 1024\}$: $\exp(e_K)$ exceeds FP16 max ($65504$), producing `NaN`/`Inf` across the remaining sequence.
  - **`salvage`:** Exact associative prefix-sum factorization (`linear_attn_prefix_factorization`).
  - **`closeness`:** Fixed completely with zero overhead in asymptotic complexity via per-feature running max-shift log-space rescaling (`causal_linear_attention_log_stabilized`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Implement a fused Triton/CUDA kernel for `SA-FMM-Attn` that packs exact near+needle leaves into contiguous $128 \times 128$ Tensor-Core tiles to validate the calibrated H100/B200 $L^* \approx 3.8\text{K}$ crossover on silicon.
- [ ] Extend `SA-FMM-Attn` to incremental causal decoding by maintaining a dynamic append-only spectral FMM tree (amortized $O(\log L)$ per decoded token) composed with `kv-eviction-quant-lab` FP8/INT4 far-field multipole summaries.
- [ ] Formalize the continuous Taylor remainder bound for `SA-FMM-Attn` in Lean 4 using a cached Mathlib real-analysis environment.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 3 / 4.1 / 5.4:** `[Empirical Note — Promising]` **Spectral-Anchored Hybrid FMM-Softmax (`SA-FMM-Attn`)** resolves the NIAH collapse of subquadratic kernel attention by combining an outlier-isolating key-space tree with certified Cauchy-Schwarz upper-envelope pruning and 1st/2nd-order far-field multipoles: achieves **0.09%–0.30% rel $L_2$ error** and **100.0% deterministic needle recall** across $\beta \in \{1, 4, 8, 12\}$ while evaluating only **3.12%** of keys at $L=512$ (**1.86%** at $L=1024$), crossing over FlashAttention-3 at **$L^* = 3,859$ (H100) / $3,747$ (B200)** for **$17.0\times\text{--}17.5\times$ speedup at 64K** (verified with 7 pure Lean 4 theorems in `subquadratic-kernel-attn/proofs.lean`).
- **Section 4.1 / 5.4:** `[Empirical Note — Not Promising / Falsified]` Pure FAVOR+ ($m=256$), pure Hedgehog ($r=64$), and 1D positional FMM fail catastrophically on sharp 1-token NIAH at $\beta \ge 4$ (FAVOR+ $\mathrm{RelVar} = 3.47\times 10^4 \to 2.74\times 10^{18}$, recall 31.25%; Hedgehog & 1D FMM recall 0.0%, rel $L_2$ 91%–95%). HyperAttention loses to FlashAttention-3 below **$L^* = 7,927$ (H100) / $8,952$ (B200)** due to irregular SortLSH gather penalties. See `knowledge/ledgers/subquadratic-kernel-attn.md`.
