# Formal Proofs & Mathematical Analysis: `silent-data-corruption-sdc-guard`

All core algebraic, complexity, falsification, and detection-separation theorems are **machine-checked in pure Lean 4.36.0 core** (`silent-data-corruption-sdc-guard/proofs.lean`, `Init` only, `0` Mathlib, `0` `sorry`, `0` custom axioms).

---

## 1. Exact $O(1/N)$ ABFT FLOP Overhead vs. $2\times$ DMR

For a Tensor Core GEMM $C = A_q B_q$ with $A_q \in \mathbb{R}^{M \times K}$ and $B_q \in \mathbb{R}^{K \times N}$:
- **GEMM FLOPs:** $F_{\text{GEMM}}(M, N, K) = 2 M N K$.
- **Dual Modular Redundancy (DMR) Extra FLOPs:** $F_{\text{DMR}}(M, N, K) = 2 M N K$ (`100%` overhead, wasting `50%` of cluster capacity).
- **`RandProj-FP32-ABFT` Extra FLOPs** with $r$ sketch rows $U \in \mathbb{R}^{r \times M}$:
  1. $P = U A_q \in \mathbb{R}^{r \times K}$: $2 r M K$ FLOPs.
  2. $S_{\text{ref}} = P B_q \in \mathbb{R}^{r \times N}$: $2 r K N$ FLOPs.
  3. $S_{\text{obs}} = U C \in \mathbb{R}^{r \times N}$: $2 r M N$ FLOPs.
  $$F_{\text{ABFT}}(M, N, K, r) = 2 r (M K + K N + M N)$$
  $$\eta(M, N, K, r) = \frac{F_{\text{ABFT}}}{F_{\text{GEMM}}} = r \left(\frac{1}{N} + \frac{1}{M} + \frac{1}{K}\right)$$
  For square $N \times N$ GEMMs, $\eta(N, r) = \frac{3r}{N} = O(1/N)$ (**Lean Theorem 1: `abft_overhead_exact_inv_n`**). Whenever $M, N, K \ge 4r$, $F_{\text{ABFT}} < F_{\text{DMR}}$ strictly (**Lean Theorem 2: `abft_strictly_cheaper_than_dmr`**). At $N = 4096, r = 2$: $\eta = 6 / 4096 = 0.1465\% < 0.15\%$, **$682.7\times$ cheaper** than DMR (**Lean Theorem 3: `abft_overhead_concrete_4096`**).

- **`TileGuard-ABFT` Extra FLOPs** with $T = M / B_M$ row tiles:
  $$F_{\text{TileGuard}}(M, N, K, r, T) = 2 r (M K + T K N + M N), \qquad \eta_{\text{tiled}} = r\left(\frac{1}{N} + \frac{1}{K} + \frac{1}{B_M}\right)$$
  At $N = 4096, r = 2, T = 8$ ($B_M = 512$): $\eta_{\text{tiled}} = 0.4883\% < 0.50\%$, **$204.8\times$ cheaper** than DMR (**Lean Theorem 4: `tiled_abft_overhead_concrete_4096`**).

---

## 2. Exact Checksum Linearity & Anti-Symmetric Dual-Flip Elimination

In exact arithmetic over any associative ring (formalized over $\mathbb{Z}$ in **Lean Theorem 5: `checksum_linearity_exact`**):
$$((u^T A) B)_j = \sum_{t=0}^{K-1} \left(\sum_{i=0}^{M-1} u_i A_{i,t}\right) B_{t,j} = \sum_{i=0}^{M-1} u_i \left(\sum_{t=0}^{K-1} A_{i,t} B_{t,j}\right) = (u^T (A B))_j$$

Suppose a column $j$ suffers an **anti-symmetric dual bit-flip** $\Delta \in \mathbb{R}^M$ with $\Delta_{i_1} = +\delta$, $\Delta_{i_2} = -\delta$ ($i_1 \ne i_2$), and $\Delta_i = 0$ elsewhere:
1. **All-Ones Checksum ($e = (1, \dots, 1)^T$) Fails Deterministically:**
   $$e^T \Delta = 1 \cdot \delta + 1 \cdot (-\delta) = 0$$
   guaranteeing a `100%` blind spot (**Lean Theorem 6: `all_ones_misses_antisymmetric_dual_flip`**).
2. **Rademacher-Continuous Sketch ($u_{p,i} = s_{p,i}(1 + \eta_{p,i})$, $s_{p,i} \sim \text{Unif}\{\pm 1\}$, $\eta_{p,i} \sim \text{Unif}[0, 0.5]$):**
   - $|u_{p,i}| \in [1.0, 1.5]$ deterministically $\implies$ **zero near-zero dead rows** (eliminating the Gaussian tail near $0$ where $|u_{p,i}| \ll 1$).
   - Continuous density on $[-1.5, -1.0] \cup [1.0, 1.5] \implies \Pr(u_{p,i_1} = u_{p,i_2}) = 0$, so $u_p^T \Delta = (u_{p,i_1} - u_{p,i_2}) \delta \ne 0$ almost surely (**Lean Theorem 7: `distinct_weights_detect_antisymmetric_dual_flip`**).

---

## 3. Adaptive Higham-RMS Threshold $\tau(K, u)$ & Detection Separation

Let $C = A_q B_q + E_{\text{round}} + E_{\text{SDC}}$, where $E_{\text{round}} = E_{\text{acc}} + E_{\text{out}}$ captures FP32 Tensor Core accumulation rounding ($u_{\text{acc}} = 2^{-24}$) and optional epilogue cast rounding ($u_{\text{out}} = 2^{-8}$ for BF16 or $2^{-4}$ for FP8-E4M3).

1. **Higham Probabilistic RMS Accumulation Noise (Higham & Mary 2019):**
   The projected accumulation discrepancy $(U E_{\text{acc}})_{p,j}$ has RMS scale
   $$\sigma_{\text{acc}, p, j} = c_{\text{acc}} \, u_{\text{acc}} \sqrt{K + M} \, \|U_{p,:}\|_2 \frac{\|A_q\|_F}{\sqrt{M}} \|B_{q,:,j}\|_2$$
2. **Epilogue Output-Cast Rounding Noise:**
   Assuming independent round-to-nearest-even errors $\delta_{i,j} \in [-u_{\text{out}}|C_{i,j}|, +u_{\text{out}}|C_{i,j}|]$ with $\mathbb{E}[\delta_{i,j}^2] \approx \frac{1}{3} u_{\text{out}}^2 C_{i,j}^2$:
   $$\sigma_{\text{out}, p, j} = \frac{u_{\text{out}}}{\sqrt{3}} \sqrt{\sum_{i=1}^{M} U_{p,i}^2 C_{i,j}^2}$$
   **Anti-Self-Masking Property:** If a single entry $C_{i,j}$ suffers a large SDC perturbation $\Delta$, the residual grows by $|U_{p,i} \Delta|$ while $\tau_{p,j} = z_\alpha \sqrt{\sigma_{\text{acc}}^2 + \sigma_{\text{out}}^2}$ grows by at most $\frac{z_\alpha u_{\text{out}}}{\sqrt{3}} |U_{p,i} \Delta|$. For $z_\alpha = 6.0$:
   - BF16 ($u_{\text{out}} = 2^{-8}$): $\frac{6.0 \cdot 2^{-8}}{\sqrt{3}} = 0.0135 \ll 1$.
   - FP8-E4M3 ($u_{\text{out}} = 2^{-4}$): $\frac{6.0 \cdot 2^{-4}}{\sqrt{3}} = 0.2165 < 1$.
   Hence a large exponent bit-flip can **never** mask itself by inflating $\sigma_{\text{out}}$.
3. **Zero False Positives & Deterministic Separation:**
   - If $|r_{\text{round}}| \le B_{\text{Higham}} \le \tau$, then $|r_{\text{round}}| \le \tau$ (**Lean Theorem 8: `zero_false_positive_above_higham_bound`**).
   - If $|s_{\text{SDC}}| > \tau + B_{\text{Higham}}$ and $|r_{\text{round}}| \le B_{\text{Higham}}$, then by the reverse triangle inequality $|s_{\text{SDC}} + r_{\text{round}}| \ge |s_{\text{SDC}}| - |r_{\text{round}}| > \tau$, guaranteeing `100%` detection (**Lean Theorem 9: `single_bit_flip_detection_separation`**).
   - Under `TileGuard-ABFT` (tile height $B_M$), $\sigma_{\text{out}}$ shrinks by $\sqrt{M / B_M}$ ($8\times$ tighter at $M=4096, B_M=64$).
4. **Online Rollback-on-Detect vs. Loss-Spike-Only Checkpoint Rollback:**
   Over $W$ steps between SDCs on an $L$-layer model, per-layer ABFT + immediate single-layer recompute wastes $W C_{\text{ABFT}} + C_{\text{layer}}$, whereas delayed loss-spike checkpoint rollback wastes $H_{\text{lag}} L C_{\text{layer}}$. In the concrete 100K-GPU regime ($L=128, \eta=0.15\%, W=500, H_{\text{lag}}=200$), ABFT+rollback wastes $>263\times$ fewer compute units (**Lean Theorem 10: `rollback_beats_loss_spike_concrete`**).

---

## 4. Machine-Checked Lean 4.36.0 Theorem Index (`proofs.lean`)

| # | Lean Theorem Name | Formal Statement |
| :--- | :--- | :--- |
| 1 | `abft_overhead_exact_inv_n` | $N \cdot \text{abftFlops}(N, N, N, r) = 3r \cdot \text{gemmFlops}(N, N, N)$ |
| 2 | `abft_strictly_cheaper_than_dmr` | $0 < r \land 4r \le M, N, K \implies \text{abftFlops} < \text{dmrExtraFlops}$ |
| 3 | `abft_overhead_concrete_4096` | At $N=4096, r=2$: overhead $< 0.15\%$ and $>682\times$ cheaper than DMR |
| 4 | `tiled_abft_overhead_concrete_4096` | At $N=4096, r=2, T=8$: tiled overhead $< 0.50\%$ and $>204\times$ cheaper than DMR |
| 5 | `checksum_linearity_exact` | $((u^T A) B)_j = (u^T (A B))_j$ over arbitrary `Fin`-indexed $\mathbb{Z}$ matrices |
| 6 | `all_ones_misses_antisymmetric_dual_flip` | $e^T \Delta_{\pm\delta} = 0$ for any $i_1 \ne i_2$ and any $\delta \in \mathbb{Z}$ |
| 7 | `distinct_weights_detect_antisymmetric_dual_flip` | $u_{i_1} \ne u_{i_2} \land \delta \ne 0 \implies u^T \Delta_{\pm\delta} \ne 0$ |
| 8 | `zero_false_positive_above_higham_bound` | $|r_{\text{round}}| \le B_{\text{Higham}} \le \tau \implies |r_{\text{round}}| \le \tau$ |
| 9 | `single_bit_flip_detection_separation` | $|r_{\text{round}}| \le B_{\text{Higham}} \land \tau + B_{\text{Higham}} < |s_{\text{SDC}}| \implies \tau < |s_{\text{SDC}} + r_{\text{round}}|$ |
| 10 | `rollback_beats_loss_spike_concrete` | $263 \cdot (W C_{\text{ABFT}} + C_{\text{layer}}) < H_{\text{lag}} L C_{\text{layer}}$ |

*(Plus 8 supporting algebraic lemmas: `finSum_zero`, `finSum_add`, `finSum_mul_left`, `finSum_mul_right`, `finSum_swap`, `finSum_single`, `dot_antiSymPerturb`, `iabs_add_ge_sub` — 18 theorems total.)*
