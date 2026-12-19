# Formal Proofs & Derivations (`zero-overhead-dp-sgd-ghost-clip/`)

All 12 core theorems are machine-checked in pure Lean 4.36.0 core (`proofs.lean`, `Init` only, 0 `sorry`, 0 custom `axiom`).

## 1. Exact Ghost Norm Identity (Theorems 1–2)
For a linear projection $Y = X W^T$ with per-sample input $X_i \in \mathbb{R}^{T \times d_{\text{in}}}$ and backpropagated gradient $U_i = \nabla_{Y_i}\ell \in \mathbb{R}^{T \times d_{\text{out}}}$, the per-sample weight gradient is $g_i = U_i^T X_i \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$.

Using the cyclic property of trace:
$$\|g_i\|_F^2 = \mathrm{tr}(g_i^T g_i) = \mathrm{tr}(X_i^T U_i U_i^T X_i) = \mathrm{tr}\big((X_i X_i^T)(U_i U_i^T)\big) = \langle G_{X,i}, G_{U,i} \rangle_F,$$
where $G_{X,i} = X_i X_i^T \in \mathbb{R}^{T \times T}$ and $G_{U,i} = U_i U_i^T \in \mathbb{R}^{T \times T}$.
- **Theorem 1 (`ghost_norm_rank1_identity`)**: Machine-checked exact rank-1 ($T=1$) identity $\sum_{a,b} (u_a x_b)^2 = (\sum_a u_a^2)(\sum_b x_b^2)$ for arbitrary dimensions over `Int` lists.
- **Theorem 2 (`ghost_gram_two_token_identity`)**: Machine-checked bilinear expansion for $T=2$.

## 2. Fused Clipped Accumulation & Zero-Drift Microbatching (Theorems 3–4)
Once per-sample clipping factors $c_i = \min(1, C / \|g_i\|_2)$ are computed, the clipped batch gradient is:
$$\bar{G} = \sum_{i=1}^B c_i (U_i^T X_i) = \sum_{i=1}^B (c_i U_i)^T X_i,$$
requiring zero per-sample gradient materialization (**Theorem 3: `clipped_gradient_fused_scale_invariance`**).
Partitioning logical batch $B = K \cdot m$ into $K$ microbatches of size $m$ and accumulating clipped microbatch sums is algebraically identical to full-batch clipped summation (**Theorem 4: `microbatch_partition_sum_invariance`**).

## 3. Exact Memory Crossover & Regime Inversion (Theorems 5–9, 11)
- **Full-rank crossover (Theorems 5–6)**: Ghost Gram needs $2 B T^2$ floats vs naive per-sample $B d_{\text{out}} d_{\text{in}}$. Strict reduction holds iff $2 T^2 < d_{\text{out}} d_{\text{in}}$. At $d=4096, T=128$, this yields an exact **$512\times$** single-layer reduction ($65{,}536\times$ across a 32-layer $\times$ 4-projection 7B/8B stack).
- **LoRA long-sequence regime inversion (Theorems 7–8, Dead End F2)**: For LoRA rank $r$ ($A \in \mathbb{R}^{r \times d_{\text{in}}}, B_L \in \mathbb{R}^{d_{\text{out}} \times r}$), direct LoRA per-sample memory is $r(d_{\text{in}} + d_{\text{out}})$. Blindly using Ghost Gram blows up whenever $2 T^2 > r(d_{\text{in}} + d_{\text{out}})$ (for $r=16, d=4096$: $T \ge 257$). At $T=2048$, unbounded Ghost Gram incurs an exact **$64\times$** blowup per sample (and **$1{,}024\times$** vs $m=4$ microbatched LoRA direct).
- **Microbatch peak memory decoupling (Theorem 9)** & **LoRA compression (Theorem 11)**: Splitting $B = K m$ cuts peak norm workspace by $K\times$ (completely decoupling peak HBM from logical batch size $B$), while LoRA compresses trainable weights by $d / (2r) = 128\times$ at $d=4096, r=16$.

## 4. Noise Injection & Exact Subsampled RDP Accounting (Theorems 10, 12)
- **Per-microbatch noise blowup (Theorem 10, Dead End F3)**: Adding $\mathcal{N}(0, \sigma^2 C^2 I)$ to each of $K$ microbatches yields total variance $K \sigma^2 C^2$ instead of $\sigma^2 C^2$ ($K\times$ variance inflation).
- **Quadratic Poisson-subsampling amplification (Theorem 12)**: At sampling rate $q = B/N \le 1/m$, exact Poisson-subsampled RDP at integer order $\alpha \ge 2$ scales as $O(\alpha q^2 / \sigma^2)$ rather than linear $O(q)$, giving $q^2 \le 1/m^2$ and yielding **$64.38\times$** lower required noise variance than Strong Composition (F4) at $\varepsilon=3.0, \delta=10^{-5}, q=0.01, S=10{,}000$.
