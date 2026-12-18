# Mathematical Proofs & Theoretical Bounds (`mla-nsa-attention-lab` Loop 2)

This document provides formal derivations and proofs for the four Loop-2 theoretical pillars:
1. **Theorem 1:** Exact Online-Softmax Tiled Parity for Absorbed MLA+NSA (`BLOCK_M=64/128, BLOCK_N=64`).
2. **Theorem 2:** Decoupled-RoPE Phase-Invariant Block Envelope (`RoPE-Bound-NSA`) — Zero False-Negative Certified Pruning & Dirichlet Kernel Cancellation Bound for Mean-Pooling ($B \ge 64$).
3. **Theorem 3:** Spectral-Energy-Guided Adaptive Subgroup Routing (`AdaGroup-MLA-NSA`) — KKT Water-Filling HBM Optimality & Exact Critical Cluster Ceiling $G^*$.
4. **Theorem 4:** Hopper 168-Register Occupancy Cliff & 228 KB SMEM Bound for 3-Branch Fusion.

---

## Theorem 1: Exact Online-Softmax Tiled Parity for Absorbed MLA+NSA

**Statement.** Let $Q_{\text{abs}} \in \mathbb{R}^{H \times d_c}$, $Q_R \in \mathbb{R}^{H \times d_R}$, and active compressed KV cache $(C, K_R) \in \mathbb{R}^{L_{\text{act}} \times d_c} \times \mathbb{R}^{L_{\text{act}} \times d_R}$ be partitioned into tiles of size $B_M \in \{64, 128\}$ along heads and $B_N = 64$ along tokens, with $T = \lceil L_{\text{act}} / B_N \rceil$ KV tiles $C^{(1)}, \dots, C^{(T)}$. Define the online recursion for head $h$ starting from $m_h^{(0)} = -\infty$, $\ell_h^{(0)} = 0$, $a_h^{(0)} = \mathbf{0} \in \mathbb{R}^{d_c}$:
$$S_h^{(t)} = \frac{1}{\sqrt{d_{qk}}}\!\left(q_{h,\text{abs}} (C^{(t)})^\top + q_{h,R} (K_R^{(t)})^\top\right), \quad m_h^{(t)} = \max\!\left(m_h^{(t-1)}, \max_j S_{h,j}^{(t)}\right)$$
$$\alpha_h^{(t)} = e^{m_h^{(t-1)} - m_h^{(t)}}, \quad P_h^{(t)} = e^{S_h^{(t)} - m_h^{(t)}}, \quad \ell_h^{(t)} = \alpha_h^{(t)} \ell_h^{(t-1)} + \sum_j P_{h,j}^{(t)}, \quad a_h^{(t)} = \alpha_h^{(t)} a_h^{(t-1)} + P_h^{(t)} C^{(t)}.$$
Then in exact arithmetic, $u_h = a_h^{(T)} / \ell_h^{(T)}$ and $\text{LSE}_h = m_h^{(T)} + \log \ell_h^{(T)}$ equal the exact un-tiled Absorbed MLA latent output and log-sum-exp, and applying $W_h^{VO} = W_h^{UV} W_h^O$ once after branch gating yields exact decode parity.

**Proof.** By induction on $t$: assume $\ell_h^{(t-1)} = \sum_{s \in \mathcal{I}_{t-1}} e^{S_{h,s} - m_h^{(t-1)}}$ and $a_h^{(t-1)} = \sum_{s \in \mathcal{I}_{t-1}} e^{S_{h,s} - m_h^{(t-1)}} c_s$, where $\mathcal{I}_{t-1}$ is the union of the first $t-1$ tiles. Multiplying by $\alpha_h^{(t)} = e^{m_h^{(t-1)} - m_h^{(t)}}$ shifts the exponent base from $m_h^{(t-1)}$ to $m_h^{(t)}$:
$$\alpha_h^{(t)} \ell_h^{(t-1)} + \sum_{s \in \mathcal{T}_t} e^{S_{h,s} - m_h^{(t)}} = \sum_{s \in \mathcal{I}_t} e^{S_{h,s} - m_h^{(t)}}, \qquad \alpha_h^{(t)} a_h^{(t-1)} + \sum_{s \in \mathcal{T}_t} e^{S_{h,s} - m_h^{(t)}} c_s = \sum_{s \in \mathcal{I}_t} e^{S_{h,s} - m_h^{(t)}} c_s.$$
At $t = T$, $\mathcal{I}_T = \{1, \dots, L_{\text{act}}\}$, so $a_h^{(T)} / \ell_h^{(T)} = \sum_{s=1}^{L_{\text{act}}} \text{softmax}(S_h)_s c_s$. Linearity of $W_h^{VO}$ preserves exactness across gated branch combinations $u_{\text{total}} = g_{\text{cmp}} u_{\text{cmp}} + g_{\text{slc}} u_{\text{slc}} + g_{\text{win}} u_{\text{win}}$. $\blacksquare$

*Empirical verification (`src/fused_kernel_model.py`):* `fp64 max_abs_err = 7.22e-16` (output), `8.88e-16` (LSE), `1.44e-15` (sparse latent); `fp32 max_abs_err = 8.36e-07 < 1e-5` for both `BLOCK_M=64` and `BLOCK_M=128`.

---

## Theorem 2: Phase-Invariant Decoupled-RoPE Block Envelope (`RoPE-Bound-NSA`)

### 2.1 Lemma (Dirichlet Kernel Phase Cancellation in Mean-Pooled RoPE Blocks)
Let $k_{s}^R = R_s k_0^R$ be a decoupled RoPE key with constant un-rotated base vector $k_0^R$ over a contiguous block $\mathcal{B} = \{s_0, \dots, s_0 + B - 1\}$ of length $B$, where $R_s^{(j)} \in SO(2)$ rotates 2D frequency pair $j \in \{0, \dots, d_R/2 - 1\}$ by angle $s \theta_j$ with $\theta_j = \text{base}^{-2j/d_R}$. Then the mean-pooled block key satisfies:
$$\left\| \frac{1}{B} \sum_{s=s_0}^{s_0+B-1} k_{s,(j)}^R \right\|_2 = D_B(\theta_j) \, \| k_{0,(j)}^R \|_2, \qquad D_B(\theta_j) = \frac{|\sin(B \theta_j / 2)|}{B |\sin(\theta_j / 2)|} \le \frac{1}{B |\sin(\theta_j / 2)|}.$$
**Proof.** Identifying $\mathbb{R}^2 \cong \mathbb{C}$, $k_{s,(j)}^R = e^{i s \theta_j} z_j$. Summing the geometric series gives $\left|\frac{1}{B}\sum_{r=0}^{B-1} e^{i (s_0 + r)\theta_j}\right| = \frac{1}{B}\left|\frac{1 - e^{i B \theta_j}}{1 - e^{i \theta_j}}\right| = \frac{|\sin(B \theta_j / 2)|}{B |\sin(\theta_j / 2)|}$. For the highest frequency pair ($\theta_0 = 1.0\text{ rad/tok}$), $D_{64}(1.0) = 0.0180$ (`98.20%` cancellation), $D_{128}(1.0) = 0.0150$ (`98.50%`), and $D_{256}(1.0) = 0.0059$ (`99.41%`). $\blacksquare$

### 2.2 Theorem (Exact Cauchy-Schwarz / Phase-Invariant Upper Bound)
For any block $\mathcal{B}$ of size $B$, let $\mu_{\mathcal{B}}^c = \frac{1}{B}\sum_{s \in \mathcal{B}} c_s^{KV}$, $\rho_{\mathcal{B}}^c = \max_{s \in \mathcal{B}} \|c_s^{KV} - \mu_{\mathcal{B}}^c\|_2$, and partition the $d_R/2$ RoPE pairs into $F$ frequency bands $\mathcal{F}_1, \dots, \mathcal{F}_F$ with block mean $\mu_{\mathcal{B}, f}^R$, **SO(2)-phase-invariant radial envelope** $E_{\mathcal{B}, f}^R = \max_{s \in \mathcal{B}} \|k_{s, f}^R\|_2$, and centered residual radius $\delta_{\mathcal{B}, f}^R = \max_{s \in \mathcal{B}} \|k_{s, f}^R - \mu_{\mathcal{B}, f}^R\|_2$. Define:
$$U_h(t, \mathcal{B}) \triangleq \frac{1}{\sqrt{d_{qk}}}\!\left[ \langle q_{h,\text{abs}}, \mu_{\mathcal{B}}^c \rangle + \|q_{h,\text{abs}}\|_2 \rho_{\mathcal{B}}^c + \sum_{f=1}^F \min\!\Big( \|q_{h,R,f}(t)\|_2 E_{\mathcal{B}, f}^R,\; \langle q_{h,R,f}(t), \mu_{\mathcal{B}, f}^R \rangle + \|q_{h,R,f}(t)\|_2 \delta_{\mathcal{B}, f}^R \Big) \right].$$
Then:
1. **Exact Upper Bound (Zero Violations):** For every head $h$, query position $t$, block $\mathcal{B}$, and token $s \in \mathcal{B}$,
   $$\max_{s \in \mathcal{B}} \ell_h(t, s) \le U_h(t, \mathcal{B}).$$
2. **Phase Invariance:** Because each $R_s^{(j)} \in SO(2)$ is orthogonal, $\|k_{s, f}^R\|_2 = \|k_{s,0,f}^R\|_2$ is strictly invariant to positional phase rotation, so $E_{\mathcal{B}, f}^R$ suffers **zero** Dirichlet phase cancellation for all $B \ge 1$.
3. **Zero False-Negative Certified Pruning:** If block $\mathcal{B}$ is pruned only when $U_h(t, \mathcal{B}) < \tau_k$ (the $k$-th largest exact/lower-bound logit), then no true top-$k$ token can ever be falsely pruned.
4. **Metadata Overhead:** Storing $(\rho_{\mathcal{B}}^c, \{E_{\mathcal{B},f}^R, \delta_{\mathcal{B},f}^R\}_{f=1}^F)$ in BF16 requires $2(1 + 2F)$ bytes/block. For $B=64, F=8, d_c=512, d_R=64$, this is $34\text{ B/block} = 0.531\text{ B/tok/layer}$ (**`0.0461%`** of raw MLA KV cache).

**Proof.** For any $s \in \mathcal{B}$, by linearity and the Cauchy-Schwarz inequality:
$$\langle q_{h,\text{abs}}, c_s^{KV} \rangle = \langle q_{h,\text{abs}}, \mu_{\mathcal{B}}^c \rangle + \langle q_{h,\text{abs}}, c_s^{KV} - \mu_{\mathcal{B}}^c \rangle \le \langle q_{h,\text{abs}}, \mu_{\mathcal{B}}^c \rangle + \|q_{h,\text{abs}}\|_2 \rho_{\mathcal{B}}^c.$$
For each RoPE frequency band $f$, Cauchy-Schwarz yields both $\langle q_{h,R,f}(t), k_{s,f}^R \rangle \le \|q_{h,R,f}(t)\|_2 \|k_{s,f}^R\|_2 \le \|q_{h,R,f}(t)\|_2 E_{\mathcal{B}, f}^R$ and $\langle q_{h,R,f}(t), k_{s,f}^R \rangle = \langle q_{h,R,f}(t), \mu_{\mathcal{B},f}^R \rangle + \langle q_{h,R,f}(t), k_{s,f}^R - \mu_{\mathcal{B},f}^R \rangle \le \langle q_{h,R,f}(t), \mu_{\mathcal{B},f}^R \rangle + \|q_{h,R,f}(t)\|_2 \delta_{\mathcal{B}, f}^R$. Taking the tighter minimum per band, summing over $f=1,\dots,F$, and taking $\max_{s \in \mathcal{B}}$ gives $\max_{s \in \mathcal{B}} \ell_h(t, s) \le U_h(t, \mathcal{B})$. $\blacksquare$

---

## Theorem 3: `AdaGroup-MLA-NSA` Water-Filling Optimality & Critical Ceiling $G^*$

### 3.1 KKT Optimality of Water-Filling Subgroup Budgets
Let heads $\{1, \dots, H\}$ be partitioned into $G$ spectral clusters $\{C_1, \dots, C_G\}$ with weights $w_g = |C_g| / H$ and sorted coarse-block probabilities $p_{g,(1)} \ge p_{g,(2)} \ge \dots \ge p_{g,(N)}$. Define the captured mass utility of cluster $g$ at budget $k_g \in \{k_{\min}, \dots, k_{\max}\}$ as $F_g(k_g) = \sum_{j=1}^{k_g} p_{g,(j)}$. Because $p_{g,(j)}$ is non-increasing, $F_g$ is discrete-concave with diminishing marginal gains $\Delta F_g(k) = p_{g,(k)}$.

Consider maximizing $\sum_{g=1}^G w_g F_g(k_g)$ subject to $\sum_{g=1}^G k_g \le K$ and $k_{\min} \le k_g \le k_{\max}$. Forming the Lagrangian $\mathcal{L}(k, \lambda) = \sum_g w_g F_g(k_g) - \lambda (\sum_g k_g - K)$, the discrete KKT optimality condition is that there exists a global water-level $\lambda^* \ge 0$ such that:
$$w_g p_{g,(j)} \ge \lambda^* \quad \forall j \in (k_{\min}, k_g^*], \qquad w_g p_{g,(j)} \le \lambda^* \quad \forall j \in (k_g^*, k_{\max}].$$
Equivalently, assigning $k_{\min}$ peak blocks to each cluster and greedily selecting remaining $(g, b)$ pairs in descending order of $w_g p_g[b]$ achieves the **exact global optimum**. Under union-aware HBM accounting ($|\bigcup_g S_g| \le K_{\text{HBM}}$), any block $b$ already present in $\bigcup_g S_g$ has zero marginal HBM cost ($\Delta C_{\text{HBM}} = 0$), strictly dominating uniform fixed-subgroup budgets whenever cluster entropies or head-to-needle alignments are non-uniform (saving $\sum_g (\max_j k_j^* - k_g^*)$ wasted block reads). $\blacksquare$

### 3.2 Critical Cluster Ceiling $G^*$ (Adversarial Collapse Boundary)
For $H$ heads, WGMMA `m`-granularity $m_{\text{tile}} = 16$, and per-group budget $k$, partitioning into $G$ clusters yields:
1. **WGMMA Tile Saturation Limit:** Mean heads per group $H / G \ge m_{\text{tile}} \iff G \le G_{\text{WGMMA}} = H / m_{\text{tile}}$ ($G_{\text{WGMMA}} = 4$ for $H=64$). For $G > 4$, Tensor Core M-tile utilization drops as $\eta_{\text{WGMMA}}(G) = \frac{H / G}{\lceil (H/G) / 16 \rceil \cdot 16} = \frac{4}{G}$ (`50%` at $G=8$, `25%` at $G=16$, `6.25%` at $G=64$).
2. **HBM Union-Load Ceiling $G^*$:** Under uncorrelated/isotropic queries ($r_{\text{eff}} = H^2 / \|A\|_F^2 \to H$), the expected union of $G$ independent top-$k$ draws from $N$ blocks is $E[|U|] = N(1 - (1 - k/N)^G) \approx G k$ for $G k \ll N$. Thus unclamped clustering collapses to ungrouped $H=64$ HBM blowup ($58.5\times$ at $G=64$). Clamping $G \le G^* = 16$ with global unique-HBM cap $K_{\text{HBM}}$ guarantees strictly bounded HBM bandwidth while still separating up to 16 distinct needles. $\blacksquare$

---

## Theorem 4: Hopper 168-Register Cliff & SMEM Capacity Bound for 3-Branch Fusion

On NVIDIA H100 (Hopper), each SM provides $R_{\text{SM}} = 65{,}536$ 32-bit registers, a hardware limit of $R_{\max} = 255$ regs/thread, an occupancy cliff at $R_{\text{cliff}} = 168$ regs/thread (beyond which 256-thread CTAs lose multi-CTA latency hiding and approach spills), and $S_{\text{SM}} = 228\text{ KB}$ configurable SMEM.

For a CTA with tile $(B_M, B_N) = (64, 64)$, latent dimension $d_c = 512$, $T$ threads/CTA, and $A_{\text{live}}$ simultaneous FP32 accumulators of width $d_{c,\text{tile}}$:
$$R_{\text{thread}} = \frac{A_{\text{live}} \cdot B_M \cdot d_{c,\text{tile}}}{T} + \frac{B_M \cdot B_N}{T} + R_{\text{meta}}.$$
- **Naive Single-Kernel 3-Branch Fusion ($A_{\text{live}}=3, d_{c,\text{tile}}=512, T=384, R_{\text{meta}}=44$):**
  $$R_{\text{thread}} = \frac{3 \cdot 64 \cdot 512}{384} + \frac{4096}{384} + 44 = 256.0 + 10.7 + 44.0 = 310.7 > 255 > 168,$$
  forcing $\lceil 310.7 - 255 \rceil \times 4 = 224\text{ B/thread}$ local-memory spills and requiring $392.0\text{ KB} > 228\text{ KB}$ SMEM — **infeasible without catastrophic spilling**.
- **2-Stage / Sequential-Accumulate Fusion ($A_{\text{live}}=1, d_{c,\text{tile}}=256, T=256, R_{\text{meta}}=36$):**
  $$R_{\text{thread}} = \frac{1 \cdot 64 \cdot 256}{256} + \frac{4096}{256} + 36 = 64.0 + 16.0 + 36.0 = 116.0 < 168,$$
  with $0\text{ B}$ spills and $128.0\text{ KB} < 228\text{ KB}$ SMEM (fitting 2-stage TMA async double buffering cleanly). $\blacksquare$
