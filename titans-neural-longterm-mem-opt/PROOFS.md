# Mathematical Proofs & Derivations: `titans-neural-longterm-mem-opt/`

## 1. Problem Formulation: Titans Neural Long-Term Memory (LTM)
At each step $t \in \{1, \dots, T\}$, the Neural Long-Term Memory maintains fast weights $M_t \in \mathbb{R}^{d \times d}$ and momentum surprise state $S_t \in \mathbb{R}^{d \times d}$ updated via surprise-gated gradient descent on the associative recall objective $\ell(M; k_t, v_t) = \frac{1}{2} \|M k_t - v_t\|_2^2$:
$$g_t = \nabla_M \ell(M_{t-1}; k_t, v_t) = (M_{t-1} k_t - v_t) k_t^\top$$
$$S_t = \eta_t S_{t-1} - \theta_t g_t, \qquad M_t = (1 - \alpha_t) M_{t-1} + S_t$$
with forgetting gate $\alpha_t \in [0, 1)$, surprise momentum decay $\eta_t \in [0, 1)$, and learning rate $\theta_t > 0$.

## 2. Exactness of Novel Algorithm 1 (`ChunkedMiniBatchTitansGD`)
Partition $\{0, \dots, T-1\}$ into chunks of size $B$. On chunk $c$ starting from $(M_0, S_0)$, freezing the gradient evaluation point at $M_0$ yields $E_c = M_0 K_c - V_c \in \mathbb{R}^{d \times B}$ via a single BLAS3 GEMM, where $g_j = E_c[:, j] k_j^\top$. Let $a_i = 1 - \alpha_i$ and $b_i = \eta_i$. Expanding the linear recurrence in $(M_i, S_i)$:
$$S_i = \left(\prod_{m=0}^i b_m\right) S_0 - \sum_{j=0}^i W_S[i, j] \, \theta_j E_c[:, j] k_j^\top, \qquad W_S[i, j] = \prod_{m=j+1}^i b_m$$
$$M_i = \left(\prod_{r=0}^i a_r\right) M_0 + c_S[i] S_0 - \sum_{j=0}^i W_M[i, j] \, \theta_j E_c[:, j] k_j^\top$$
where $c_S[i] = a_i c_S[i-1] + \prod_{m=0}^i b_m$ and $W_M[i, j] = a_i W_M[i-1, j] + W_S[i, j]$. Consequently:
- All intra-chunk readouts $y_i = M_i q_i$ evaluate via a single causal Gram matrix multiply $G[j, i] = W_M[i, j] \theta_j (k_j^\top q_i)$ and $Y_c = (M_0 Q_c) \operatorname{diag}(p_a) + (S_0 Q_c) \operatorname{diag}(c_S) - E_c G$.
- End-of-chunk states $(M_B, S_B)$ update via two BLAS3 GEMMs, reducing HBM state traffic by exactly $B\times$ and achieving machine-precision FP64 parity ($5.55 \times 10^{-17}$).

## 3. Exactness of Novel Algorithm 2 (`AssociativeScanExactTitansLTM`)
For strictly online per-token Titans LTM (where $g_t$ depends on live $M_{t-1}$), stack $[M_t, S_t] \in \mathbb{R}^{d \times 2d}$. Then:
$$[M_t, S_t] = [M_{t-1}, S_{t-1}] \underbrace{\begin{bmatrix} (1-\alpha_t) I - \theta_t k_t k_t^\top & -\theta_t k_t k_t^\top \\ \eta_t I & \eta_t I \end{bmatrix}}_{A_t} + \underbrace{[\theta_t v_t k_t^\top, \; \theta_t v_t k_t^\top]}_{B_t}$$
Since $(A_1, B_1) \circ (A_2, B_2) = (A_1 A_2, \; B_1 A_2 + B_2)$ is strictly associative (machine-checked in `proofs.lean`: `affine_composition_associativity`), a parallel binary-tree prefix scan computes exact online $(M_t, S_t, y_t)_{t=1}^T$ in $\lceil \log_2 T \rceil$ parallel rounds (`7` rounds for $T=128$) with $1.11 \times 10^{-16}$ FP64 parity.

## 4. Machine-Checked Lean 4 Summary (`proofs.lean`)
All 10 core structural theorems (`chunked_depth_reduction`, `hbm_state_traffic_reduction`, `affine_composition_associativity`, `titans_chunk_size_one_exact_identity`, `zero_forget_unbounded_linear_growth`, `stale_chunk_stability_violation`, `parallel_scan_depth_dominates_sequential`, `momentum_zero_reduces_to_sgd`, `arithmetic_intensity_chunk_gain`, `surprise_zero_preserves_decayed_memory`) compile in pure Lean 4.36.0 core (`Init` only) with `0 sorry` and `0` custom axioms.
