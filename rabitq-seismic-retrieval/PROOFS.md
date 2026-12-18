# Mathematical Proofs & Formal Guarantees (`rabitq-seismic-retrieval`)

This document provides the complete derivations for the two Loop-2 novel algorithms (**`AR-RaBitQ`** and **`Seismic-RaBitQ-Hybrid`**) and the AVX-512 FastScan hardware invariants. Core algebraic, bit-budget, non-overflow, and pruning-soundness theorems are additionally machine-checked in Lean 4 (`proofs.lean`, zero `sorry`, zero custom axioms).

---

## 1. Novel Method 1: Anisotropic Residual-Subspace RaBitQ (`AR-RaBitQ`)

Let $\{x_i\}_{i=1}^N \subset \mathbb{R}^D$ be a corpus of dense embeddings with centroid $c = \frac{1}{N}\sum_{i=1}^N x_i$, centered document residuals $o = x - c$, and centered query residual $q_r = q - c$.

### Setup: Exact Orthogonal Subspace Decomposition
Let $U_r \in \mathbb{R}^{D \times r}$ ($U_r^\top U_r = I_r$) contain the top-$r$ orthonormal eigenvectors of the residual covariance $\Sigma = \frac{1}{n}\sum_i o_i o_i^\top$, and let $V_\perp \in \mathbb{R}^{D \times (D-r)}$ ($V_\perp^\top V_\perp = I_{D-r}$, $U_r^\top V_\perp = 0$) span its orthogonal complement $\mathcal{S}_r^\perp$ of dimension $D_\perp = D - r$ (with $4 \mid D_\perp$).

Every residual decomposes uniquely and orthogonally as:
$$o = U_r \alpha_x + o_\perp, \qquad q_r = U_r \alpha_q + q_\perp,$$
where $\alpha_x = U_r^\top o \in \mathbb{R}^r$, $\alpha_q = U_r^\top q_r \in \mathbb{R}^r$, and $o_\perp, q_\perp \in \mathcal{S}_r^\perp$. By exact centroid-residual decomposition (Lean 4: `centroid_residual_ip_decomposition_exact`) and orthogonality $o_\parallel \perp q_\perp, o_\perp \perp q_\parallel$ (Lean 4: `ar_rabitq_orthogonal_split_exact`):
$$\langle x, q \rangle = \langle c, q \rangle + \langle o, c \rangle + \langle \alpha_x, \alpha_q \rangle + \|o_\perp\|_2 \|q_\perp\|_2 \langle \bar{o}_\perp, \bar{q}_\perp \rangle.$$

### Estimator Definition (`AR-RaBitQ`)
1. **Principal Subspace ($\mathbb{R}^r$, $b_{\text{hi}} \in \{4, 8\}$ bits/dim):** Let $q_{\max} = 2^{b_{\text{hi}}-1} - 1$ and per-vector step $s_x = \|\alpha_x\|_\infty / q_{\max}$. Quantize each coordinate $j \in \{1,\dots,r\}$ via **independent unbiased stochastic rounding**:
   $$\hat{\alpha}_{x,j} = s_x \cdot \left(\left\lfloor \frac{\alpha_{x,j}}{s_x} \right\rfloor + \text{Bernoulli}\!\left(\frac{\alpha_{x,j}}{s_x} - \left\lfloor \frac{\alpha_{x,j}}{s_x} \right\rfloor\right)\right).$$
2. **Orthogonal Complement ($\mathcal{S}_r^\perp \cong \mathbb{R}^{D_\perp}$, 1 bit/dim):** Draw a Haar-random orthogonal matrix $P_\perp \in O(D_\perp)$ independent of stochastic rounding, set $Q_\perp = V_\perp P_\perp^\top \in \mathbb{R}^{D \times D_\perp}$, and rotate $\tilde{o}_\perp = Q_\perp^\top o / \|o_\perp\|_2$, $\tilde{q}_\perp = Q_\perp^\top q_r / \|q_\perp\|_2$. Form the 1-bit RaBitQ codebook vector $\bar{x}_\perp = \text{sign}(\tilde{o}_\perp)/\sqrt{D_\perp}$ and estimator:
   $$\hat{s}_\perp = \|o_\perp\|_2 \|q_\perp\|_2 \frac{\langle \bar{x}_\perp, \tilde{q}_\perp \rangle}{\langle \bar{x}_\perp, \tilde{o}_\perp \rangle}.$$
3. **Combined `AR-RaBitQ` Estimator:**
   $$\hat{s}_{\text{AR}}(x, q) = \langle c, q \rangle + \langle o, c \rangle + \langle \hat{\alpha}_x, \alpha_q \rangle + \hat{s}_\perp.$$

---

### Theorem 1 (Exact Unbiasedness of `AR-RaBitQ`)
For any $x, q \in \mathbb{R}^D$:
$$\mathbb{E}[\hat{s}_{\text{AR}}(x, q)] = \langle x, q \rangle.$$

**Proof.** By linearity of expectation:
- For each $j \in \{1,\dots,r\}$, writing $u_j = \alpha_{x,j}/s_x$, $\mathbb{E}[\hat{\alpha}_{x,j}] = s_x(\lfloor u_j \rfloor + (u_j - \lfloor u_j \rfloor)) = s_x u_j = \alpha_{x,j}$, hence $\mathbb{E}[\langle \hat{\alpha}_x, \alpha_q \rangle] = \langle \alpha_x, \alpha_q \rangle$.
- On $\mathbb{S}^{D_\perp - 1}$, decomposing $\bar{x}_\perp = \langle \bar{x}_\perp, \tilde{o}_\perp \rangle \tilde{o}_\perp + e_\perp$ with $e_\perp \perp \tilde{o}_\perp$, Haar symmetry of $P_\perp$ implies $\mathbb{E}[e_\perp \mid \tilde{o}_\perp] = 0$, hence $\mathbb{E}[\hat{s}_\perp] = \|o_\perp\|_2 \|q_\perp\|_2 \langle \tilde{o}_\perp, \tilde{q}_\perp \rangle = \langle o_\perp, q_\perp \rangle$.
Summing the exact centroid terms yields $\mathbb{E}[\hat{s}_{\text{AR}}(x, q)] = \langle x, q \rangle$. $\blacksquare$

---

### Theorem 2 (Exact Variance Reduction Ratio & Anisotropy Crossover Threshold)
Let $\eta_x = \|o_\parallel\|_2^2 / \|o\|_2^2$ and $\eta_q = \|q_\parallel\|_2^2 / \|q_r\|_2^2$ be the fractions of residual energy captured in $\mathcal{S}_r$. Since stochastic rounding and $P_\perp$ are independent, the total MSE of `AR-RaBitQ` satisfies:
$$\text{MSE}(\hat{s}_{\text{AR}}) = \text{Var}(\langle \hat{\alpha}_x - \alpha_x, \alpha_q \rangle) + \text{Var}(\hat{s}_\perp) \le \frac{s_x^2}{4} \|\alpha_q\|_2^2 + (1 - \eta_x)(1 - \eta_q) \|o\|_2^2 \|q_r\|_2^2 \frac{1 - \cos^2 \theta_\perp}{\cos^2 \theta_\perp (D - r - 1)}.$$

**Proof.**
1. Each stochastic-rounding error $\delta_j = \hat{\alpha}_{x,j} - \alpha_{x,j}$ is independent, zero-mean, and supported on an interval of length $s_x$, so by Popoviciu's inequality $\text{Var}(\delta_j) \le s_x^2 / 4$. Thus $\text{Var}(\sum_j \delta_j \alpha_{q,j}) \le \frac{s_x^2}{4}\|\alpha_q\|_2^2$.
2. On $\mathcal{S}_r^\perp$, $\|o_\perp\|_2^2 = (1 - \eta_x)\|o\|_2^2$ and $\|q_\perp\|_2^2 = (1 - \eta_q)\|q_r\|_2^2$. Since the orthogonal residual error vector $e_\perp$ is uniformly distributed on the $(D_\perp - 2)$-sphere orthogonal to $\tilde{o}_\perp$ with squared norm $1 - \cos^2 \theta_\perp$ ($\cos \theta_\perp = \langle \bar{x}_\perp, \tilde{o}_\perp \rangle$), its variance along $\tilde{q}_\perp$ is $\frac{1 - \cos^2 \theta_\perp}{\cos^2 \theta_\perp (D_\perp - 1)}$. $\blacksquare$

**Corollary (Equal-Bit-Budget Dominance & Exact Isotropic `breaks_at` Crossover):**
The code bit budget of `AR-RaBitQ` is $r b_{\text{hi}} + (D - r) \le B D$ whenever $r(b_{\text{hi}} - 1) \le (B - 1)D$ (Lean 4: `ar_rabitq_bit_budget_general`; for $D=768, r=108, b_{\text{hi}}=8$, $1524 < 1536 = 2D$, Lean 4: `ar_rabitq_768_beats_2bit_budget`).
With $b_{\text{hi}} = 8$ ($q_{\max} = 127$), the principal-subspace variance term is $\le 1.55 \times 10^{-5} \|\alpha_x\|_2^2 \|\alpha_q\|_2^2$, negligible relative to complement variance. Hence `AR-RaBitQ` strictly beats uniform $B$-bit RaBitQ at equal bits/dim iff:
$$(1 - \eta_r)^2 \cdot \frac{D - 1}{D - r - 1} < \frac{\text{Var}(\text{RaBitQ-}B)}{\text{Var}(\text{RaBitQ-1})}.$$
For $B = 2$ (empirical variance ratio $\approx 0.237$, $D=768, r=108$):
$$\eta_r^{\star} = 1 - \sqrt{0.237 \cdot \frac{659}{767}} \approx \mathbf{0.548}.$$
- **Anisotropic regime ($\eta_r \approx 0.963 \gg 0.548$):** $(1 - 0.963)^2 \cdot 1.164 \approx 0.0016$ — yielding an empirical **$6.19\times$ RMSE reduction** ($38.3\times$ MSE reduction) over uniform 2-bit RaBitQ at strictly fewer bits (`1.984` vs `2.00` b/d).
- **Isotropic Gaussian `breaks_at` ($\eta_r \approx 0.297 < 0.548$):** Complement shrinkage is insufficient; `AR-RaBitQ` loses to uniform 2-bit RaBitQ (`RMSE 0.0208 vs 0.0133`).
- **4-bit Principal Quantization `breaks_at` ($b_{\text{hi}} = 4, q_{\max} = 7$):** $\frac{s_x^2}{4}\|\alpha_q\|_2^2$ grows $(127/7)^2 = 329\times$ larger and swamps the complement savings, proving INT8 ($b_{\text{hi}} = 8$) is required for the principal subspace.

---

### Theorem 3 (Certified Concentration Error Bound for `AR-RaBitQ`)
Define $\sigma_\perp = \|o_\perp\|_2 \|q_\perp\|_2 \frac{\sqrt{1 - \cos^2 \theta_\perp}}{\cos \theta_\perp \sqrt{D_\perp - 1}}$. For any $c_0 > 0$:
1. **Deterministic-plus-Lévy Certified Bound:** With $\epsilon_{\text{AR}}^{\text{det}}(c_0) = s_x \|\alpha_q\|_1 + c_0 \sigma_\perp$,
   $$\mathbb{P}\!\left(|\hat{s}_{\text{AR}}(x, q) - \langle x, q \rangle| > \epsilon_{\text{AR}}^{\text{det}}(c_0)\right) \le 2 \exp\!\left(-\frac{c_0^2}{2}\right).$$
2. **Sub-Gaussian Convolution Bound:** With $\sigma_\parallel = \frac{1}{2} s_x \|\alpha_q\|_2$ (Hoeffding's lemma on $[a_j, a_j + s_x]$), $\delta_\parallel + \delta_\perp$ has sub-Gaussian scale $\sqrt{\sigma_\parallel^2 + \sigma_\perp^2}$, yielding $\epsilon_{\text{AR}}^{\text{subg}}(c_0) = c_0 \sqrt{\sigma_\parallel^2 + \sigma_\perp^2}$.

**Proof.** Since $|\hat{\alpha}_{x,j} - \alpha_{x,j}| \le s_x$ holds with probability 1 for every $j$, $|\langle \hat{\alpha}_x - \alpha_x, \alpha_q \rangle| \le s_x \|\alpha_q\|_1$ almost surely. By the triangle inequality, $|\delta_\parallel + \delta_\perp| > s_x \|\alpha_q\|_1 + c_0 \sigma_\perp$ implies $|\delta_\perp| > c_0 \sigma_\perp$, whose probability is bounded by Lévy's spherical concentration inequality $2 \exp(-c_0^2 / 2)$ on $\mathbb{S}^{D_\perp - 1}$. $\blacksquare$

---

## 2. Novel Method 2: Certified Joint `Seismic-RaBitQ-Hybrid` Upper-Bound Pruning

For hybrid linear-combination scoring $S_{\text{hybrid}}(x, q) = \lambda_s \langle x_{\text{sp}}, q_{\text{sp}} \rangle + \lambda_d \langle x_{\text{dn}}, q_{\text{dn}} \rangle$ with $\lambda_s, \lambda_d > 0$ and current $k$-th heap threshold $\theta_k$:

### Theorem 4 (Two-Stage Certified Hybrid Pruning Soundness)
1. **Stage 1 (Block-Level Cauchy-Schwarz + Seismic Summary Bound):** For any block $B$ with dense centroid $c_B$ and exact radius $R_B = \max_{x \in B} \|x_{\text{dn}} - c_B\|_2$, every $x \in B$ satisfies $\langle x_{\text{dn}}, q_{\text{dn}} \rangle \le \langle c_B, q_{\text{dn}} \rangle + R_B \|q_{\text{dn}}\|_2 =: U_{\text{dn}}^{\text{blk}}(B, q)$. Under exact summary mass ($\alpha = 1.0, h_{\text{factor}} = 1.0$), $s_{\text{sp}}(x, q) \le U_{\text{sp}}(B, q)$, so skipping $B$ when $\lambda_s U_{\text{sp}}(B, q) + \lambda_d U_{\text{dn}}^{\text{blk}}(B, q) < \theta_k$ is 100% sound.
2. **Stage 2 (Document-Level Certified RaBitQ Bound):** For any unvisited document $x \in B$ with exact sparse score $s_{\text{sp}}(x, q)$ and 1-bit RaBitQ upper bound $U_{\text{dn}}^{\text{doc}}(x, q; c_0) = \hat{s}_{\text{RaBitQ}}(x, q) + c_0 \sigma_{\text{RaBitQ}}(x, q)$, whenever $\langle x_{\text{dn}}, q_{\text{dn}} \rangle \le U_{\text{dn}}^{\text{doc}}(x, q; c_0)$ holds, pruning $x$ when $\lambda_s s_{\text{sp}}(x, q) + \lambda_d U_{\text{dn}}^{\text{doc}}(x, q; c_0) < \theta_k$ **never prunes any document with true hybrid score $\ge \theta_k$** (Lean 4: `hybrid_upper_bound_pruning_soundness`).
3. **False-Pruning Tail Probability:** By one-sided Lévy concentration, for any true top-$k$ document $x^*$,
   $$\mathbb{P}\!\left(x^* \text{ falsely pruned in Stage 2}\right) \le \mathbb{P}\!\left(\langle x_{\text{dn}}^*, q_{\text{dn}} \rangle > \hat{s}_{\text{RaBitQ}} + c_0 \sigma_{\text{RaBitQ}}\right) \le \exp\!\left(-\frac{c_0^2}{2}\right)$$
   ($\le 1.11\%$ at $c_0 = 3.0$; $\le 0.0335\%$ at $c_0 = 4.0$). Conversely, setting $c_0 = 0.0$ (uncalibrated point estimate) raises the per-document false-prune probability to $50\%$ whenever $S_{\text{hybrid}}(x^*, q) \approx \theta_k$, causing empirical recall collapse on high-variance dense residuals. $\blacksquare$

---

## 3. AVX-512 FastScan Hardware Invariants

### Theorem 5 (`uint16` Accumulator Non-Overflow)
With 4-bit nibble packing ($M = D / 4$ nibbles) and `uint8` LUT entries in $[0, 255]$, the exact maximum accumulated sum is $255 M$. For all $D \le 1024$ ($M \le 256$), $255 M \le 65{,}280 < 65{,}536 = 2^{16}$ (Lean 4: `fastscan_uint16_no_overflow`, `fastscan_768_uint16_no_overflow`), guaranteeing bit-exact `uint16` accumulation in AVX-512 `_mm512_add_epi16` without widening to `int32` inside the inner loop. $\blacksquare$
