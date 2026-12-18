# Mathematical Proofs & Complexity Derivations (`vlm-token-pruning-lab/`)

This document provides formal derivations and proof sketches for the novel Loop-2 algorithms (**`ST-Submod-VLM`** and **`Rev-Delta-Paging`**) and the Loop-1/Loop-2 compression invariants. Core algebraic and submodularity theorems are also **machine-checked in pure Lean 4 core** (`proofs.lean`, zero `sorry`, zero custom axioms, verified via `lean vlm-token-pruning-lab/proofs.lean`).

---

## Theorem 1: Monotonicity, Submodularity & $(1 - 1/e)$ Coverage Guarantee of `ST-Submod-VLM`

### Formulation
Let $V = \{(t, r, c) : t \in [T], r \in [H], c \in [W]\}$ be the spatio-temporal visual token ground set with $|V| = N = T \cdot P$ ($P = H \cdot W$), and let each patch embedding $x_v \in \mathbb{S}^{d-1}$ be L2-normalized. Define the non-negative spatio-temporal kernel:
$$K(v, u) = \max\big(0,\, x_v^\top x_u\big) \cdot \exp\!\left(-\frac{|t_v - t_u|}{\tau_t}\right) \in [0, 1], \quad \tau_t > 0.$$
Given strictly positive ground-token importance weights $w(v) > 0$ and non-negative modular surprise weights $\phi_{\text{surprise}}(u) \ge 0$, define the `ST-Submod-VLM` objective over a selected token subset $S \subseteq V$:
$$F(S) = \sum_{v \in V} w(v) \max_{u \in S} K(v, u) + \lambda \sum_{u \in S} \phi_{\text{surprise}}(u), \quad \lambda \ge 0, \quad \max_{u \in \emptyset} K(v, u) := 0.$$

### Proof
1. **Normalization:** For $S = \emptyset$, $F(\emptyset) = 0$.
2. **Monotonicity:** For any $S \subseteq V$ and $e \in V \setminus S$, $\max_{u \in S \cup \{e\}} K(v, u) = \max\big(\max_{u \in S} K(v, u),\, K(v, e)\big) \ge \max_{u \in S} K(v, u)$. Since $w(v) > 0$ and $\lambda \phi_{\text{surprise}}(e) \ge 0$, the marginal gain satisfies:
   $$\Delta_F(e \mid S) = F(S \cup \{e\}) - F(S) = \sum_{v \in V} w(v) \max\big(0,\, K(v, e) - m_S(v)\big) + \lambda \phi_{\text{surprise}}(e) \ge 0,$$
   where $m_S(v) := \max_{u \in S} K(v, u)$. *(Machine-checked in `proofs.lean`: `facility_location_monotone`.)*
3. **Submodularity (Diminishing Returns):** Let $S \subseteq T \subseteq V$ and $e \in V \setminus T$. Because $S \subseteq T$, we have $m_S(v) \le m_T(v)$ for every $v \in V$. For any scalar $s = K(v, e) \ge 0$:
   $$\max(0, s - m_T(v)) \le \max(0, s - m_S(v)).$$
   Multiplying by $w(v) > 0$, summing over all $v \in V$, and adding the identical modular term $\lambda \phi_{\text{surprise}}(e)$ to both sides yields:
   $$\Delta_F(e \mid T) \le \Delta_F(e \mid S).$$
   *(Machine-checked for arbitrary finite ground sets in `proofs.lean`: `facility_location_diminishing_returns` and `st_submod_vlm_objective_submodular`.)*
4. **$(1 - 1/e)$ Approximation & Exactness of Lazy-Greedy (CELF):** By Nemhauser, Wolsey & Fisher (1978), greedy maximization of any normalized, monotone, submodular function subject to cardinality $|S| \le k$ satisfies:
   $$F(S_{\text{greedy}}) \ge \left(1 - \left(1 - \frac{1}{k}\right)^k\right) F(S^*) > \left(1 - \frac{1}{e}\right) F(S^*) \approx 0.6321\, F(S^*).$$
   Furthermore, by submodularity, marginal gains can only decrease across iterations, so Minoux's (1978) Lazy-Greedy (CELF) priority queue returns the **exact same subset** $S_{\text{greedy}}$ while evaluating only a small fraction of candidate gains per step.
5. **Block-Local Decomposition & Online Dual Certificate:** Partitioning $V$ into disjoint temporal blocks $V = \bigsqcup_{b=1}^{B} V_b$ with per-block budgets $\sum_b k_b = k$ yields $F_{\text{block}}(S) = \sum_{b=1}^{B} F_b(S_b)$. Because each $F_b$ is normalized, monotone, and submodular, running Lazy-Greedy on each block satisfies $F_b(S_b) \ge (1 - 1/e) F_b(S_b^*)$, and summing over $b$ preserves the $(1 - 1/e)$ guarantee over the block-decomposed optimum. Moreover, at termination on each block $b$, submodularity gives the computable **online dual upper bound**:
   $$F_b(S_b^*) \le F_b(S_b) + \sum_{j=1}^{k_b} \Delta_{(j)}(S_b),$$
   where $\Delta_{(1)} \ge \Delta_{(2)} \ge \dots$ are the top-$k_b$ remaining marginal gains. Empirically across $T \in \{16, 32, 64\}$ at $R = 5\%$, `ST-Submod-VLM` achieves $F(S) / \text{UB} \in [0.987, 0.989] \gg 0.6321$. $\blacksquare$

---

## Theorem 2: Information-Theoretic Transient Surprise Separation

### Formulation
Model temporal continuity of a patch at coordinate $(r, c)$ via an isotropic von Mises-Fisher (vMF) conditional predictor centered at the adjacent frame's embedding:
$$p(x_{t,r,c} \mid x_{t-1,r,c}) = C_d(\kappa)\exp\!\big(\kappa\, x_{t,r,c}^\top x_{t-1,r,c}\big), \quad \kappa > 0.$$
The conditional Shannon self-information (surprise) up to an additive constant is:
$$I(x_{t,r,c} \mid x_{t-1,r,c}) = -\log p(x_{t,r,c} \mid x_{t-1,r,c}) = \kappa\big(1 - \cos(x_{t,r,c}, x_{t-1,r,c})\big) + \text{const}.$$
Defining the symmetric transient surprise for interior frames $0 < t < T - 1$ as
$$\Delta_t^{\text{sym}}(r,c) = \min\!\Big(1 - \cos(x_{t,r,c}, x_{t-1,r,c}),\; 1 - \cos(x_{t,r,c}, x_{t+1,r,c})\Big),$$
and the combined temporal surprise $\Delta_t(r,c) = \frac{1}{2}\Delta_t^{\text{fwd}}(r,c) + \frac{1}{2}\Delta_t^{\text{sym}}(r,c)$, we pair it with Loop-1's $5\times 5$ Window-Novelty HF score $s_{\text{hf}}(t,r,c)$:
$$\phi_{\text{surprise}}(t,r,c) = s_{\text{hf}}(t,r,c) \cdot \big(1 + \eta\, \Delta_t(r,c)\big), \quad \eta > 0.$$

### Separation Result
- **Persistent Static UI/Watermark/HUD Icons:** Present identically on frames $t-1, t, t+1$ with sensor noise $\epsilon \ll 1$, so $1 - \cos(x_t, x_{t\pm 1}) = \frac{1}{2}\|x_t - x_{t\pm 1}\|_2^2 \le \epsilon^2 / 2 \approx 0$. Hence $\Delta_t \approx 0$ and $\phi_{\text{surprise}} \approx s_{\text{hf}}$. Spatial-only Loop-1 `hf_anchor_sieve` cannot distinguish persistent UI icons from transient OCR needles and fails at $R=5\%$ (`22.2%–25.0%` transient OCR survival).
- **1-Frame Transient OCR Event at $t^*$:** Differs from the background on *both* $t^*-1$ and $t^*+1$ by cosine gap $\delta_{\text{ocr}} = 1 - \cos(x_{\text{ocr}}, x_{\text{bg}}) \approx 1.0$, yielding $\Delta_{t^*}^{\text{sym}} = \delta_{\text{ocr}} \approx 1.0$ and amplifying $\phi_{\text{surprise}}$ by $(1 + \eta \delta_{\text{ocr}}) \approx 4\times$ above persistent static icons. Thus `ST-Submod-VLM` achieves `100.0%` transient 1-frame OCR survival at $95\%$ pruning ($R=5\%$). $\blacksquare$

---

## Theorem 3: Exact Host-DRAM Compression & Reconstruction Error Bounds of `Rev-Delta-Paging`

### Compression Ratio
Consider a $T$-frame stream with $P$ patches/frame, GOP keyframe stride $G \ge 1$, keyframe patch size $b_k = 2 d_{\text{vit}}$ bytes (FP16), active temporal-delta fraction $\rho_\delta = a / P \in [0, 1]$ per non-keyframe (patches with $\|x_{t,p} - x_{k_t, p}\|_2 > \tau_\delta$), and per-delta-patch storage $b_\delta$ bytes:
- **FP16 Exact Delta:** $b_\delta = 2 d_{\text{vit}} + 2$ bytes (FP16 delta + `uint16` patch index).
- **INT8 Symmetric Delta:** $b_\delta = d_{\text{vit}} + 4$ bytes (INT8 delta + FP16 scale + `uint16` patch index).

Per GOP of $G$ frames, host DRAM is $B_{\text{paged}} = P b_k + (G - 1) a b_\delta$, while Loop-1 raw per-frame ViT offload uses $B_{\text{raw}} = G P b_k$. The exact compression ratio over raw ViT offload is:
$$\text{CR}_{\text{delta/ViT}} = \frac{G \cdot b_k}{b_k + (G - 1)\cdot \rho_\delta \cdot b_\delta}.$$
For $G = 16$, $P = 576$, $d_{\text{vit}} = 1024$ ($b_k = 2048$ B):
- At $\rho_\delta \le 10\%$ ($a \le 58$), **INT8-delta** achieves $\text{CR}_{\text{delta/ViT}} \ge \mathbf{9.0\times}$ (measured `9.71×` at $\rho_\delta = 8.6\%$, `7.41 MB` vs `72.0 MB` at $T=64$) and **FP16-delta** achieves $\text{CR}_{\text{delta/ViT}} \ge \mathbf{6.0\times}$ (measured `6.98×`, `10.31 MB` vs `72.0 MB`).
- Combined with Loop-1's exact $64\times$ ratio of Pre-LLM ViT embeddings vs. 32-layer GQA LLM KV cache ($L=32, H_{kv}=8, d_h=128$), total host-DRAM reduction vs. full LLM KV offload is:
  $$\text{CR}_{\text{delta/KV}} = 64 \cdot \text{CR}_{\text{delta/ViT}} \ge \mathbf{576\times} \quad (\text{measured } \mathbf{621.6\times} \text{ INT8},\; \mathbf{446.9\times} \text{ FP16}).$$
*(All exact inequalities machine-checked in `proofs.lean`: `pre_llm_vit_offload_64x_exact`, `rev_delta_paging_int8_ge_9x`, `rev_delta_paging_fp16_ge_6x`, `rev_delta_paging_vs_full_kv_ge_576x`.)*

### Reconstruction Error Bounds
Let $\hat{x}_{t,p}$ be the reconstructed patch embedding from keyframe $x_{k_t, p}$:
1. **Omitted Static Patches ($\|x_{t,p} - x_{k_t,p}\|_2 \le \tau_\delta$):** Since $\hat{x}_{t,p} = x_{k_t,p}$ and both are unit vectors:
   $$\|x_{t,p} - \hat{x}_{t,p}\|_2 \le \tau_\delta \implies \cos(x_{t,p}, \hat{x}_{t,p}) = 1 - \frac{1}{2}\|x_{t,p} - \hat{x}_{t,p}\|_2^2 \ge 1 - \frac{\tau_\delta^2}{2}.$$
   For $\tau_\delta = 0.16$, every static patch is guaranteed $\cos \ge 0.9872$ (empirical mean across 64 frames: `0.9983`).
2. **Active FP16 Delta Patches:** Exact up to FP16 rounding ($\|x_{t,p} - \hat{x}_{t,p}\|_2 \le 2^{-10}\sqrt{d}$, empirical max `4.14e-4`).
3. **Active INT8 Symmetric Delta Patches:** With scale $s = \|\delta_{t,p}\|_\infty / 127$, per-coordinate quantization error is $\le s/2$, giving worst-case L2 error:
   $$\|x_{t,p} - \hat{x}_{t,p}\|_2 \le \frac{\sqrt{d}}{254}\|\delta_{t,p}\|_\infty \quad (\text{empirical max } 0.0107,\; \text{mean frame cos } 0.9983). \quad \blacksquare$$

---

## Proposition 4: Exact $O(N^2)$ Submodular Wall vs. Block-Local Nyström $O(N \cdot m)$ Scaling

For a $T$-frame stream with $N = T \cdot P$ tokens:
- **Exact Global Submodular Facility Location:** Materializing the $N \times N$ FP32 similarity matrix requires $4 N^2$ bytes and $2 N^2 d_{\text{vit}}$ FLOPs. At $T = 64, P = 576$ ($N = 36{,}864$):
  $$\text{Mem}_{\text{exact}} = 4 \times 36{,}864^2 = 5{,}435{,}817{,}984\text{ B} = \mathbf{5{,}184.0\text{ MB}} \;(5.06\text{ GB}), \quad \text{FLOPs}_{\text{exact}} = \mathbf{2{,}783.1\text{ GFLOPs}}.$$
- **Block-Local + Nyström Landmark `ST-Submod-VLM`:** With temporal block size $W_t = 4$ ($M_b = W_t P = 2{,}304$) and $m = 160$ surprise-anchored landmarks per block, peak FP32 similarity memory is $4 M_b m = \mathbf{1.41\text{ MB}}$ (**`3,686.4×` smaller**, machine-checked in `proofs.lean`: `block_local_vs_exact_n2_memory_wall`) and total FLOPs are $2 N m d_{\text{vit}} = \mathbf{12.08\text{ GFLOPs}}$ (**`230.4×` fewer**). $\blacksquare$
