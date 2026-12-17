# Mathematical Proofs & Bounds (`ssm-hybrid-state-routing`)

## 1. Structured State Space Duality (Mamba-2 SSD Equivalence)

**Theorem 1 (Recurrent $\equiv$ Semiseparable Quadratic $\equiv$ Chunkwise SSD).**
Let $Q, K \in \mathbb{R}^{L \times d_s}$, $V \in \mathbb{R}^{L \times d_h}$, scalar decays $\alpha_t \in (0, 1]$, and initial state $S_{-1} = 0$. Define the recurrent state:
$$S_t = \alpha_t S_{t-1} + v_t k_t^T, \qquad y_t = S_t q_t.$$
Then $Y = (M_\alpha \odot (Q K^T)) V$, where $(M_\alpha)_{t, j} = \prod_{r=j+1}^{t} \alpha_r$ for $j \le t$ and $0$ for $j > t$.

*Proof.* Unrolling the linear recurrence yields $S_t = \sum_{j=0}^{t} \left(\prod_{r=j+1}^{t} \alpha_r\right) v_j k_j^T$. Multiplying on the right by $q_t$:
$$y_t = \sum_{j=0}^{t} (M_\alpha)_{t, j} (q_t^T k_j) v_j = \left[(M_\alpha \odot (Q K^T)) V\right]_t.$$
Partitioning $\{0, \dots, L-1\}$ into contiguous chunks of length $C$ splits the sum at chunk boundary $s$:
$$y_{s+\tau} = \underbrace{\left(\prod_{r=s}^{s+\tau} \alpha_r\right) S_{s-1} q_{s+\tau}}_{\text{inter-chunk}} + \underbrace{\sum_{j=s}^{s+\tau} (M_\alpha)_{s+\tau, j} (q_{s+\tau}^T k_j) v_j}_{\text{intra-chunk}},$$
giving exact algebraic equivalence (`max_abs_err < 1e-12` in FP64; verified in `verify.py`). $\square$

---

## 2. Gated DeltaNet Chunkwise WY Equivalence & Exact Rank-1 Overwrite

**Theorem 2 (Exact Chunkwise WY Form of Gated DeltaNet).**
Consider the Gated DeltaNet recurrence:
$$S_t = \alpha_t S_{t-1} (I - \beta_t k_t k_t^T) + \beta_t v_t k_t^T = \alpha_t S_{t-1} + u_t k_t^T, \qquad u_t := \beta_t (v_t - \alpha_t S_{t-1} k_t).$$
Over a chunk of length $C$ starting from $S_{\text{init}}$ with cumulative decay $\gamma_t = \prod_{r=0}^{t} \alpha_r$, let $A \in \mathbb{R}^{C \times C}$ be strictly lower-triangular with $A_{t, j} = \beta_t \frac{\gamma_t}{\gamma_j} (k_t^T k_j)$ for $j < t$. Then $I + A$ is unit lower-triangular (unconditionally invertible), and:
$$U = U_{\text{val}} - W S_{\text{init}}^T, \qquad W = (I + A)^{-1} \operatorname{diag}(\beta \odot \gamma) K, \qquad U_{\text{val}} = (I + A)^{-1} \operatorname{diag}(\beta) V.$$

*Proof.* Unrolling $S_t = \alpha_t S_{t-1} + u_t k_t^T$ gives $S_t = \gamma_t S_{\text{init}} + \sum_{j=0}^{t} \frac{\gamma_t}{\gamma_j} u_j k_j^T$. Substituting $\alpha_t S_{t-1} k_t = \gamma_t S_{\text{init}} k_t + \sum_{j=0}^{t-1} \frac{\gamma_t}{\gamma_j} (k_t^T k_j) u_j$ into $u_t = \beta_t (v_t - \alpha_t S_{t-1} k_t)$ yields $(I + A) U = \operatorname{diag}(\beta) (V - \operatorname{diag}(\gamma) K S_{\text{init}}^T)$. Solving with $(I + A)^{-1}$ separates the state-independent parallel factors $(W, U_{\text{val}})$ from $S_{\text{init}}$ (`max_abs_err < 1e-12` in FP64; verified in `verify.py`). $\square$

**Corollary 2.1 (Exact Selective Variable Overwrite).**
If $\|k_t\|_2 = 1$, $\alpha_t = 1$, and $\beta_t = 1$, then:
1. $S_t k_t = S_{t-1} (k_t - k_t (k_t^T k_t)) + v_t (k_t^T k_t) = v_t$ (exact single-step overwrite with $0$ residual from old value).
2. For any orthogonal slot $k' \perp k_t$, $S_t k' = S_{t-1} k'$ (zero disturbance to idle variables).

**Corollary 2.2 (Non-Orthogonal Single-Pass Forgetting Rate).**
If $M$ distinct random isotropic unit keys $k_1, \dots, k_M \in \mathbb{S}^{d_s-1}$ are written sequentially with $\alpha_t = 1, \beta_t = 1$, each subsequent projection $(I - k_t k_t^T)$ shrinks an earlier key's component in expectation by $\mathbb{E}[1 - (k_t^T k_j)^2] = 1 - 1/d_s$. After $M - j$ subsequent writes, the expected signal amplitude of key $k_j$ decays as $(1 - 1/d_s)^{M-j} \approx e^{-(M-j)/d_s}$.

---

## 3. Scalar-Decay Recency-vs-Retention Impossibility Lemma

**Lemma 3 (Inescapable Dilemma for Scalar Decay $\alpha$).**
Consider $V$ orthogonal variable slots updated under scalar-decay SSD $S_t = \alpha S_{t-1} + v_t k_t^T$ ($\alpha \in (0, 1]$). Suppose a "hot" variable is overwritten after $\Delta_{\text{ow}}$ steps (requiring old-value suppression $\alpha^{\Delta_{\text{ow}}} \le \epsilon_{\text{ow}}$), while a "cold" variable sits idle for $\Delta_{\text{idle}}$ steps (requiring retention $\alpha^{\Delta_{\text{idle}}} \ge \tau_{\text{ret}}$ above the noise/precision floor). Then both constraints hold simultaneously **if and only if**:
$$\tau_{\text{ret}}^{1 / \Delta_{\text{idle}}} \le \alpha \le \epsilon_{\text{ow}}^{1 / \Delta_{\text{ow}}} \iff \frac{\Delta_{\text{idle}}}{\Delta_{\text{ow}}} \le \frac{\ln(1 / \tau_{\text{ret}})}{\ln(1 / \epsilon_{\text{ow}})}.$$
Whenever $\Delta_{\text{idle}} / \Delta_{\text{ow}}$ exceeds this ratio (e.g., $\Delta_{\text{idle}} = 60, \Delta_{\text{ow}} = 8, \tau_{\text{ret}} = 0.05, \epsilon_{\text{ow}} = 0.25 \implies 7.5 > 2.16$), **no scalar decay $\alpha \in (0, 1]$ can simultaneously overwrite hot variables and retain cold variables**. Gated DeltaNet breaks this barrier by decoupling key-specific erasure $(I - \beta_t k_t k_t^T)$ from global scalar decay $\alpha_t$. $\square$

---

## 4. Exact State-Capacity Information-Theoretic & Algebraic Walls $M^*(d_h, d_s)$

**Theorem 4 (Three-Regime State-Capacity Wall).**
For a fixed-size linear recurrent state $S \in \mathbb{R}^{d_h \times d_s}$ (per head, $n_h$ heads) storing $M$ independent key-value pairs $(k_i, v_i)$ with unit keys $k_i \in \mathbb{S}^{d_s-1}$ and $C$ equiprobable orthonormal value prototypes ($H(V) = \log_2 C$ bits):

1. **Exact Zero-Error Linear Readout Wall (Algebraic Rank Limit):**
   Linear retrieval $y_i = S k_i = v_i$ for all $i = 1, \dots, M$ requires $S K^T = V^T$. Since $\operatorname{rank}(S) \le \min(d_h, d_s)$, arbitrary mappings on $M$ keys can be solved exactly only when:
   $$M \le M^*_{\text{exact}}(d_s) = d_s \quad (\text{per head; } n_h d_s \text{ with disjoint head routing}).$$

2. **Additive Superposition Wall (Exact SIR Law):**
   For additive SSD ($S = \sum_{i=1}^M v_i k_i^T$), retrieving $k_j$ gives $S k_j = v_j + \sum_{i \neq j} (k_i^T k_j) v_i$. Because $\mathbb{E}[(k_i^T k_j)^2] = 1/d_s$ for isotropic unit vectors on $\mathbb{S}^{d_s-1}$ and $\|v_i\|_2 = 1$, the exact Signal-to-Interference Ratio is:
   $$\operatorname{SIR}_{\text{add}}(M, d_s) = \frac{\|v_j\|_2^2}{\mathbb{E}\left[\left\|\sum_{i \neq j} (k_i^T k_j) v_i\right\|_2^2\right]} = \frac{d_s}{M - 1}.$$
   Achieving top-1 classification error $\le \delta$ among $C$ classes via sub-Gaussian tail + union bound requires $\operatorname{SIR} \ge 2 \ln(C / \delta)$, yielding:
   $$M^*_{\text{add}}(d_s, C, \delta) = 1 + \frac{d_s}{2 \ln(C / \delta)} = \Theta\!\left(\frac{d_s}{\ln C}\right).$$

3. **Information-Theoretic Bit-Capacity Wall (Even with Nonlinear Readout):**
   At $b_{\text{eff}}$ effective bits per state scalar, the state carries at most $n_h d_h d_s b_{\text{eff}}$ bits, bounding lossless storage of $M$ independent $H(V)$-bit values by:
   $$M^*_{\text{info}}(d_h, d_s) = \frac{n_h d_h d_s b_{\text{eff}}}{H(V)}.$$

---

## 5. Exact Decode Memory Crossover Length $L^*_{\text{mem}}$

**Proposition 5 (Ultra-Short Sequence Regime Inversion).**
Equating per-layer SSM state bytes ($n_h d_h d_s b$) to GQA Attention KV-cache bytes ($2 n_{kv} d_h L b$) yields the exact crossover length:
$$L^*_{\text{mem}} = \frac{n_h d_s}{2 n_{kv}}.$$
For a standard 7B/8B GQA-8 model ($n_h = 32, n_{kv} = 8, d_s = 128$), $L^*_{\text{mem}} = 256$ tokens. For $L < 256$, fixed-state SSM actually consumes **more** state memory per layer than GQA-8 KV cache; for $L \gg 256$, SSM savings scale linearly as $L / L^*_{\text{mem}}$ (`16×` at 4K, `128×` at 32K, `512×` at 128K, `4096×` at 1M ignoring the 4-token conv buffer). $\square$
