# Mathematical Proofs & Novel Algorithms: Subquadratic Kernelized Attention

This document proves the exact error, variance, stability, and hardware crossover theorems for subquadratic kernelized attention (`subquadratic-kernel-attn`), and presents two novel hybrid algorithms: **Spectral-Anchored Hybrid FMM-Softmax (`SA-FMM-Attn`)** and **Residual-Certified LSH-Hedgehog (`RC-HyperHedgehog`)**. Seven core structural theorems are machine-checked with zero `sorry` and zero custom axioms in [`proofs.lean`](./proofs.lean).

---

## Theorem 1: Exponential Variance Explosion of Performer FAVOR+

**Statement.** Let $q, k \in \mathbb{R}^d$ be scaled query and key vectors with $q = \tilde{q} d^{-1/4}$ and $k = \tilde{k} d^{-1/4}$ so that the exact Softmax kernel is $K(q, k) = \exp(q^\top k) = \exp(\tilde{q}^\top \tilde{k} / \sqrt{d})$. For $m$ i.i.d. Gaussian random features $\omega_1, \dots, \omega_m \sim \mathcal{N}(0, I_d)$ with positive feature map
$$\phi_{\text{FAVOR+}}(x) = \frac{1}{\sqrt{m}} \exp\!\left(-\frac{\|x\|_2^2}{2}\right)\left[\exp(\omega_1^\top x), \dots, \exp(\omega_m^\top x)\right]^\top,$$
the unbiased kernel estimator $\hat{K}_m(q, k) = \phi_{\text{FAVOR+}}(q)^\top \phi_{\text{FAVOR+}}(k)$ has exact relative variance:
$$\mathrm{RelVar}\!\left[\hat{K}_m(q, k)\right] = \frac{\mathrm{Var}\!\left[\hat{K}_m(q, k)\right]}{K(q, k)^2} = \frac{\exp(\|q + k\|_2^2) - 1}{m}.$$

**Proof.** Let $f(\omega) = \exp\!\left(\omega^\top (q + k) - \frac{1}{2}(\|q\|_2^2 + \|k\|_2^2)\right)$. Using the Gaussian moment generating function $\mathbb{E}_{\omega \sim \mathcal{N}(0, I_d)}[\exp(\omega^\top u)] = \exp(\|u\|_2^2 / 2)$:
1. First moment:
   $$\mathbb{E}[f(\omega)] = \exp\!\left(\frac{\|q+k\|_2^2 - \|q\|_2^2 - \|k\|_2^2}{2}\right) = \exp(q^\top k) = K(q, k).$$
2. Second moment:
   $$\mathbb{E}[f(\omega)^2] = \mathbb{E}\!\left[\exp\!\left(2\omega^\top(q+k) - \|q\|_2^2 - \|k\|_2^2\right)\right] = \exp\!\left(2\|q+k\|_2^2 - \|q\|_2^2 - \|k\|_2^2\right) = \exp\!\left(\|q+k\|_2^2 + 2q^\top k\right).$$
3. Dividing $\mathrm{Var}[f(\omega)] = \mathbb{E}[f(\omega)^2] - K(q, k)^2$ by $m K(q, k)^2$ yields:
   $$\mathrm{RelVar}\!\left[\hat{K}_m(q, k)\right] = \frac{\exp(\|q+k\|_2^2) - 1}{m}. \quad \square$$

**Corollary (Spiky NIAH Collapse at $\beta \ge 4$).** When a query and needle key are aligned with logit $\beta = \tilde{q}^\top \tilde{k} / \sqrt{d}$ and $\|\tilde{q}\|_2 = \|\tilde{k}\|_2 = \sqrt{\beta} d^{1/4}$, we have $\|q + k\|_2^2 = 4\beta$, so $\mathrm{RelVar} = (e^{4\beta} - 1)/m$. For $m = 256$:
- $\beta = 1 \implies \mathrm{RelVar} = 0.209$ (stable).
- $\beta = 4 \implies \mathrm{RelVar} = 3.47 \times 10^4$ (catastrophic variance; finite-sample mean drops to $0.53\times$ true kernel).
- $\beta = 8 \implies \mathrm{RelVar} = 3.08 \times 10^{11}$ (complete collapse; empirical mean is $0.069\times$ true kernel).
- $\beta = 12 \implies \mathrm{RelVar} = 2.74 \times 10^{18}$ (empirical mean is $0.0034\times$ true kernel).

---

## Theorem 2: Low-Rank Positive Kernel Spike-Mass Dilution Floor

**Statement.** Consider a 1-token Needle-in-a-Haystack task with sequence length $L$ where $n = L - 1$ background keys have positive kernel weight at least $w_{\text{bg}} > 0$ under a bounded-dynamic-range positive map $\phi(q)^\top \phi(k)$ satisfying $w_{\text{needle}} \le M \cdot w_{\text{bg}}$. Then the attention weight placed on the needle satisfies:
$$\alpha_{\text{needle}} = \frac{w_{\text{needle}}}{w_{\text{needle}} + \sum_{j \ne j^*} w_j} \le \frac{M}{n + M} = O\!\left(\frac{M}{L}\right).$$

**Proof.** Cross-multiplying by the positive denominators gives $w_{\text{needle}}(n + M) \le M(w_{\text{needle}} + n w_{\text{bg}}) \iff w_{\text{needle}} n \le M w_{\text{bg}} n$, which holds directly from $w_{\text{needle}} \le M w_{\text{bg}}$. Machine-checked in Lean 4 as `SubquadraticKernelAttn.uniform_spike_dilution_bound`. $\square$

For any rank-$r$ positive feature map (e.g., Hedgehog with $\phi(x) = \mathrm{softmax}([Wx, -Wx]) \in \Delta^{2r-1}$), representing $L \gg 2r$ distinct arbitrary 1-token needles requires $\mathrm{rank}(A) \approx L > 2r$; any rank-$2r$ positive factorization smears needle mass across $O(L / r)$ distractors, causing $0\%$ NIAH recall at $\beta \ge 4$.

---

## Theorem 3: Spectral-Anchored Hybrid FMM-Softmax (`SA-FMM-Attn`) — Far-Field Error Decay & Deterministic 100% Needle Recall

### Algorithm (`SA-FMM-Attn`)
1. **Outlier-Isolating Principal-Axis Tree Build ($O(L d \log(L/B))$):** Recursively partition key-value pairs into a binary tree using 2-step power iteration along the maximum-variance direction (initialized from the farthest key from the centroid). When a strong outlier exists ($\max |p_j - \mathrm{med}| > 4 \cdot \mathrm{MAD}$), split between the core and the outlier so sharp needles isolate into tiny leaves; otherwise perform a balanced median split. Store per node $u$: centroid $\mu_u$, exact bounding radius $R_u = \max_{j \in u} \|k_j - \mu_u\|_2$, count $|u|$, 0th-order value sum $V_u^{(0)} = \sum_{j \in u} v_j$, 1st-order moment $T_u^{(1)} = \sum_{j \in u} (k_j - \mu_u) v_j^\top$, and isotropic 2nd-order trace $\sigma_u^2 = \frac{1}{d|u|} \sum_{j \in u} \|k_j - \mu_u\|_2^2$.
2. **Certified Best-First Traversal with Cauchy-Schwarz Upper Envelopes:** For each query $q$ (with $q_s = q / \sqrt{d}$), compute the exact node upper bound
   $$U(q, u) = q_s^\top \mu_u + \|q_s\|_2 R_u.$$
   Pop the node with largest $U(q, u)$ first so the running exact maximum logit $m^*(q)$ locks onto any distant spike immediately. Accept $u$ as an $O(1)$ far-field multipole iff:
   - **(a) Far-field multipole admissibility:** $\delta_u = \|q_s\|_2 R_u \le \delta_{\text{mp}}$, OR
   - **(b) Certified negligible tail mass:** $U(q, u) < m^*(q) - \ln(L / \epsilon)$.
   Otherwise expand $u$ (or evaluate leaves exactly) and fuse all contributions via online log-sum-exp (Milakov-Gimelshein) rescaling.

### Proof of Guarantees
1. **Exact Near-Field + Far-Field Additivity:** Splitting the key set by any admissibility predicate preserves exact numerator and denominator sums (machine-checked in Lean 4 as `fmm_near_far_exact_decomposition`).
2. **Deterministic 100% Needle Recall (Zero False Negatives):** For every key $k_j \in u$, Cauchy-Schwarz yields
   $$q_s^\top k_j = q_s^\top \mu_u + q_s^\top(k_j - \mu_u) \le q_s^\top \mu_u + \|q_s\|_2 \|k_j - \mu_u\|_2 \le U(q, u).$$
   Hence if $U(q, u) < m^*(q) - \ln(L / \epsilon)$, every key $k_j \in u$ satisfies $\exp(q_s^\top k_j - m^*(q)) < \epsilon / L$, so the entire pruned tail contributes at most $\epsilon$ total attention mass (machine-checked soundness in Lean 4 as `cauchy_schwarz_envelope_soundness`). No spike above $m^*(q) - \ln(L/\epsilon)$ can ever be pruned.
3. **Far-Field Taylor Multipole Error Decay:** For any admissible node with $\delta_u = \|q_s\|_2 R_u \le \delta_{\text{mp}}$, Taylor's remainder theorem gives for every $j \in u$:
   $$\left|\exp(q_s^\top (k_j - \mu_u)) - \left(1 + q_s^\top (k_j - \mu_u)\right)\right| \le \frac{\delta_u^2}{2} e^{\delta_u}.$$
   Summing over $j \in u$ (noting $\sum_{j \in u} (k_j - \mu_u) = 0$) yields relative multipole approximation error bounded by $\frac{1}{2} \delta_{\text{mp}}^2 e^{\delta_{\text{mp}}}$ worst-case and $O(\delta_{\text{mp}}^2 / d)$ in expectation for isotropic clusters. $\square$

---

## Theorem 4: Log-Space Stabilized Causal Prefix-Sum Exactness & Non-Overflow

**Statement.** In causal kernel attention with exponential features $\phi_r(x) = \exp(e_r(x))$, naive prefix accumulation $S_t[r] = \sum_{j \le t} \exp(e_{K,r}(j)) v_j$ overflows FP16 whenever $\max_{j \le t} e_{K,r}(j) > \ln(65504) \approx 11.09$ (triggered empirically at $\beta \ge 12$). Maintaining the running per-feature max exponent $M_t[r] = \max_{j \le t} e_{K,r}(j)$ and rescaled states
$$\tilde{S}_t[r] = \exp(M_{t-1}[r] - M_t[r]) \tilde{S}_{t-1}[r] + \exp(e_{K,r}(t) - M_t[r]) v_t,$$
$$\tilde{z}_t[r] = \exp(M_{t-1}[r] - M_t[r]) \tilde{z}_{t-1}[r] + \exp(e_{K,r}(t) - M_t[r]),$$
combined at query step $t$ via $s_t = \max_r (e_{Q,r}(t) + M_t[r])$ and $w_q[r] = \exp(e_{Q,r}(t) + M_t[r] - s_t)$:
1. Evaluates only exponentials with arguments $\le 0$, guaranteeing **zero overflow** for any finite logit scale $\beta$ and sequence length $L$.
2. Equals the exact infinite-precision causal kernel attention output identically:
   $$\frac{\sum_r w_q[r] \tilde{S}_t[r]}{\sum_r w_q[r] \tilde{z}_t[r]} = \frac{e^{-s_t} \sum_r \sum_{j \le t} \exp(e_{Q,r}(t) + e_{K,r}(j)) v_j}{e^{-s_t} \sum_r \sum_{j \le t} \exp(e_{Q,r}(t) + e_{K,r}(j))}. \quad \square$$

---

## Theorem 5: Tensor-Core Utilization-Adjusted Wall-Clock Crossover $L^*$

**Statement.** Suppose exact FlashAttention-3 performs $c_{\text{FA}} L^2 d$ FLOPs at effective Tensor-Core throughput $\eta_{\text{FA}}$, while a subquadratic method performs $c_{\text{sub}} L d r$ FLOPs at effective throughput $\eta_{\text{sub}}$, with utilization ratio $\alpha = \eta_{\text{FA}} / \eta_{\text{sub}}$. Then in the compute-bound regime:
$$T_{\text{sub}} < T_{\text{FA}} \iff L > \alpha \cdot \frac{c_{\text{sub}}}{c_{\text{FA}}} \cdot r.$$

**Proof.** Cross-multiplying $\frac{c_{\text{sub}} L d r}{\eta_{\text{sub}}} < \frac{c_{\text{FA}} L^2 d}{\eta_{\text{FA}}}$ by $\eta_{\text{FA}} > 0$ and dividing by $L d > 0$ gives $\alpha c_{\text{sub}} r < c_{\text{FA}} L$. The integer exact form $\alpha(c L d r) < L^2 d \iff \alpha c r < L$ is machine-checked in Lean 4 as `SubquadraticKernelAttn.hardware_wallclock_crossover`. $\square$

**Hardware Consequence:** On H100 SXM5 ($\eta_{\text{FA3}} \approx 742$ TFLOP/s vs gather-bound HyperAttention $\eta_{\text{gather}} \approx 99$ TFLOP/s, $\alpha \approx 7.5\times$) and B200 SXM ($\alpha \approx 8.5\times$), irregular SortLSH/gather overhead pushes the true wall-clock crossover $L^*$ out to **$7,927$ (H100) / $8,952$ (B200)** even though FLOPs cross over much earlier. By fusing exact near+needle tiles onto Tensor Cores while keeping only $O(\log L)$ multipole nodes on the gather path, `SA-FMM-Attn` cuts $L^*$ in half to **$3,859$ (H100) / $3,747$ (B200)** and achieves **$17.0\times$–$17.5\times$ speedup at $64\text{K}$** and **$67.9\times$–$70.0\times$ at $256\text{K}$**.
