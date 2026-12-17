# Mathematical Analysis & Proofs (`latent-reasoning-coconut/`)

## 1. Continuous BFS Superposition Capacity Bound (JL / Welch SNR)

Let $E = \{u_1, \dots, u_N\} \subset \mathbb{S}^{d-1}$ be unit-norm isotropic node embeddings in $\mathbb{R}^d$, and let a continuous latent hidden state represent an active BFS frontier $\mathcal{F}_t \subseteq \{1, \dots, N\}$ of size $k = |\mathcal{F}_t|$ via normalized superposition:
$$h_t = \frac{1}{\sqrt{k}} \sum_{v \in \mathcal{F}_t} u_v.$$
For any query node $w \in \{1, \dots, N\}$, the inner-product readout $s(w) = \langle h_t, u_w \rangle$ satisfies:
- If $w \in \mathcal{F}_t$: $\mathbb{E}[s(w)] = \frac{1}{\sqrt{k}}$ and $\operatorname{Var}(s(w)) = \frac{k - 1}{k d}$.
- If $w \notin \mathcal{F}_t$: $\mathbb{E}[s(w)] = 0$ and $\operatorname{Var}(s(w)) = \frac{1}{d}$.

The pairwise margin $s(w_+) - s(w_-)$ between a frontier node $w_+ \in \mathcal{F}_t$ and a non-frontier node $w_- \notin \mathcal{F}_t$ has mean $\mu = \frac{1}{\sqrt{k}}$ and variance $\sigma^2 = \frac{2k - 1}{k d}$, giving signal-to-noise ratio:
$$\text{SNR}(d, k) = \frac{\mu^2}{\sigma^2} = \frac{d}{2k - 1} \approx \frac{d}{2k}.$$
By a union bound over all $N$ nodes, exact top-$k$ frontier recovery with failure probability $\le \delta$ requires
$$k \le \frac{d}{4 \ln(N / \delta)}.$$
**Consequence:** Continuous latent reasoning executes $k$-way parallel BFS in $D$ forward steps whenever $k \ll d / \ln N$, whereas greedy explicit CoT commits to a single discrete node at step 1 (accuracy $0.5 + \frac{1}{2b}$ on $b$-branching deceptive DAGs) and backtracking DFS CoT requires $\Theta(b D)$ (or $\Theta(b^D)$ on multi-level trees) discrete tokens.

---

## 2. Discrete Argmax Error-Correction vs. Continuous Latent Lyapunov Drift

Consider an exact $K$-step symbolic recurrence $x_{t+1} = f_t(x_t)$ over a finite alphabet $\Sigma$ ($|\Sigma| = M$) embedded as an orthonormal basis $\{e_1, \dots, e_M\} \subset \mathbb{R}^d$ with pairwise separation $\Delta = \min_{i \neq j} \|e_i - e_j\|_2 = \sqrt{2}$. Suppose each neural layer approximates the exact permutation operator $P_t$ with bounded per-step error $\| \hat{T}_t - P_t \|_{\text{op}} \le \epsilon_0$ and local Jacobian expansion rate $e^{\lambda}$ ($\lambda > 0$).

1. **Explicit Discrete CoT ($p = 1$):**
   At every step $t$, vocabulary projection + argmax defines a nearest-symbol quantization map $\Pi_\Sigma(h) = e_{\arg\max_j \langle h, e_j \rangle}$. Whenever the single-step error satisfies $\epsilon_0 < \frac{\Delta}{2} = \frac{1}{\sqrt{2}}$, we have $\Pi_\Sigma(\hat{T}_t e_{x_t}) = e_{x_{t+1}}$ **identically**, resetting accumulated error to $0$ at every step. Thus exactness holds for **all horizons $K \ge 1$**.
2. **Pure Continuous Latent Rollout ($p = \infty$):**
   Without intermediate quantization, perturbations propagate as
   $$\|\delta h_K\| \lesssim \epsilon_0 \sum_{j=0}^{K-1} e^{\lambda j} = \epsilon_0 \frac{e^{\lambda K} - 1}{e^{\lambda} - 1}.$$
   Once $\|\delta h_K\| \ge \Delta / 2$, final readout fails; for expansive dynamics ($\lambda > 0$), accuracy collapses exponentially for $K > K_{\text{crit}} = \frac{1}{\lambda} \ln\!\left(1 + \frac{\Delta (e^\lambda - 1)}{2\epsilon_0}\right)$.
3. **Hybrid Periodic Discrete-Readout Anchoring (period $p$):**
   Applying $\Pi_\Sigma$ every $p$ latent steps resets $\|\delta h\|$ to $0$ at $t \in \{p, 2p, \dots\}$, preserving exactness across arbitrary total horizon $K$ if and only if:
   $$p < \frac{1}{\lambda} \ln\!\left(1 + \frac{\Delta (e^\lambda - 1)}{2\epsilon_0}\right),$$
   while eliminating $(1 - 1/p)$ of intermediate LM-head vocabulary GEMMs.

---

## 3. Why RMSNorm Alone Prevents Norm Explosion, Not Representation Collapse

Consider a linear-dominant recurrent latent step $h_{t+1} = \text{RMSNorm}(W h_t)$ where $W$ has spectral gap $|\lambda_1| > |\lambda_2| \ge \dots \ge |\lambda_d|$. Although RMSNorm enforces $\|h_t\|_2 = \sqrt{d}$ for all $t$, iterating $\text{RMSNorm}(W \cdot)$ is projective power iteration:
$$\frac{|\langle h_K, v_j \rangle|}{|\langle h_K, v_1 \rangle|} = \left|\frac{\lambda_j}{\lambda_1}\right|^K \frac{|\langle h_0, v_j \rangle|}{|\langle h_0, v_1 \rangle|} \xrightarrow{K \to \infty} 0 \quad \forall j \ge 2.$$
Hence effective rank collapses toward $1$ as $K \to 16\text{--}32$ even when $\|h_K\|_2$ is constant! Adding an identity **residual anchor** $h_{t+1} = \text{RMSNorm}(h_t + \alpha F(h_t))$ with small $\alpha$ and orthogonal/spectral-bounded $F$ keeps the Jacobian $J_t \approx I + \alpha DF(h_t)$ near-isometric ($\lambda_{\max} \approx 0$), preserving full effective rank across $K \le 32$.

---

## 4. H100 Roofline & Speculative-Decoding Incompatibility Crossover

Let $t_{\text{cot}}$ and $t_{\text{lat}}$ be the per-step decode latencies with and without the $V \times d$ LM-head GEMM + FP32 softmax/sampling, and let $\gamma_{\text{eff}}(B)$ be the effective speedup of lossless token-level speculative decoding (e.g. EAGLE-3) on Explicit CoT at batch size $B$. Because continuous latent thoughts have no discrete draft tokens for rejection sampling, Coconut requires $K \cdot t_{\text{lat}} + t_{\text{cot}}$ time versus $(T_{\text{CoT}} \cdot t_{\text{cot}}) / \gamma_{\text{eff}}(B)$ for CoT + EAGLE-3. Coconut is strictly faster if and only if its step compression ratio $R = T_{\text{CoT}} / K$ exceeds:
$$R > R^*(B, K) = \gamma_{\text{eff}}(B) \left(\frac{t_{\text{lat}}}{t_{\text{cot}}} + \frac{1}{K}\right).$$
When $R < R^*$, Explicit CoT + EAGLE-3 dominates Coconut in wall-clock latency while maintaining exact discrete symbolic fidelity.
