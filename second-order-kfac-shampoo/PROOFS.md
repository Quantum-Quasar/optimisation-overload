# Mathematical Proofs & Complexity Derivations (`second-order-kfac-shampoo`)

This document derives the closed-form optimality, stability, and memory-scaling theorems for second-order optimizers (K-FAC, Distributed Shampoo, SOAP) and our two novel algorithms (**`AdaFreq-SOAP`** and **`WS-NS-Inv`**). Core algebraic and inequality theorems are additionally machine-checked in pure Lean 4.36.0 core (`proofs.lean`, 0 `sorry`, 0 custom axioms).

---

## Theorem 1: Optimal Amortization Frequency $T^*_{\text{inv}}$ Minimizing Total Wall-Clock Time

**Setup.** Let $C_0 > 0$ be the forward + backward + lightweight elementwise optimizer step time, and let $C_{\text{inv}} > 0$ be the wall-clock cost of refreshing the Kronecker preconditioner (eigendecomposition or matrix inverse root). When refreshed every $T \ge 1$ steps, the exact amortized per-step cost is:
$$C_{\text{step}}(T) = C_0 + \frac{C_{\text{inv}}}{T}.$$
*(Machine-checked strict monotonicity and crossover budget: `SecondOrderProofs.amortized_step_cost_strict_monotone` and `SecondOrderProofs.amortization_overhead_crossover` in `proofs.lean`.)*

Suppose preconditioner staleness inflates the number of optimization steps required to reach target loss $\epsilon$ linearly in the staleness window:
$$N_{\text{steps}}(T) = N_0 \bigl(1 + \gamma (T - 1)\bigr), \qquad \gamma \in (0, 1),$$
where $\gamma$ is the curvature-drift sensitivity (small in flat basins, large during early sharp curvature transitions).

**Theorem 1.** *The total wall-clock time to target loss $\epsilon$,*
$$W(T) = N_{\text{steps}}(T) \cdot C_{\text{step}}(T) = N_0 \bigl(1 + \gamma (T - 1)\bigr)\left(C_0 + \frac{C_{\text{inv}}}{T}\right),$$
*is strictly convex on $T > 0$ and attains its unique global minimum at:*
$$T^*_{\text{inv}} = \sqrt{\frac{C_{\text{inv}} (1 - \gamma)}{\gamma C_0}}.$$

**Proof.** Expanding $W(T) / N_0$:
$$f(T) = (1 - \gamma) C_0 + \gamma C_{\text{inv}} + \gamma C_0 T + \frac{(1 - \gamma) C_{\text{inv}}}{T}.$$
Differentiating with respect to $T > 0$:
$$f'(T) = \gamma C_0 - \frac{(1 - \gamma) C_{\text{inv}}}{T^2}, \qquad f''(T) = \frac{2(1 - \gamma) C_{\text{inv}}}{T^3} > 0.$$
Since $f''(T) > 0$ for all $T > 0$, $f$ is strictly convex. Setting $f'(T^*_{\text{inv}}) = 0$ yields $T^*_{\text{inv}} = \sqrt{\frac{C_{\text{inv}}(1 - \gamma)}{\gamma C_0}}$. $\blacksquare$

**Corollary (Why Adaptive Frequency Beats Any Fixed $T_{\text{inv}}$).** Because $\gamma(t)$ is time-varying ($\gamma(t) \gg 0.05$ during early loss transitions or phase shifts, and $\gamma(t) \to 10^{-3}$ in stable late basins), any fixed $T_{\text{inv}}$ is strictly suboptimal in at least one phase. Setting $T(t)$ inversely proportional to instantaneous subspace drift achieves the dynamic envelope $\min_{T(t)} \sum_t W_t(T(t))$.

---

## Theorem 2: Exact $O(d^2)$ Rotated-Basis Subspace Drift (`AdaFreq-SOAP`)

**Setup.** In SOAP, at step $t$, the optimizer maintains orthogonal eigenbases $Q_L \in O(m), Q_R \in O(n)$ and rotates every gradient into the eigenbasis as $G'_t = Q_L^\top G_t Q_R$. Instead of accumulating $L_t = \beta L_{t-1} + (1-\beta) G_t G_t^\top$ in the ambient basis and paying $O(m^3)$ to test alignment with $Q_L$, `AdaFreq-SOAP` maintains the rotated accumulator:
$$C_{L,t} = \beta C_{L,t-1} + (1 - \beta) G'_t (G'_t)^\top.$$

**Theorem 2.** *(a) Algebraic Exactness:* $C_{L,t} = Q_L^\top L_t Q_L$ identically at every step $t$ between refreshes.
*(b) Exact $O(m^2)$ Drift Metric:* The relative off-diagonal Frobenius energy in the current eigenbasis satisfies:
$$\Delta(Q_L, L_t) := \frac{\|Q_L^\top L_t Q_L - \operatorname{diag}(Q_L^\top L_t Q_L)\|_F}{\|L_t\|_F} = \frac{\sqrt{\|C_{L,t}\|_F^2 - \sum_{i=1}^m (C_{L,t})_{ii}^2}}{\|C_{L,t}\|_F} \in [0, 1],$$
computable in $O(m^2)$ scalar operations with **zero** additional matrix multiplications.
*(c) Exact Refresh:* Diagonalizing $C_{L,t} = U \Lambda U^\top$ and updating $Q_L \leftarrow Q_L U$, $C_{L,t} \leftarrow \Lambda$ produces the exact eigendecomposition of $L_t$.

**Proof.**
(a) Since $G'_t = Q_L^\top G_t Q_R$ and $Q_R Q_R^\top = I_n$, $G'_t (G'_t)^\top = Q_L^\top G_t Q_R Q_R^\top G_t^\top Q_L = Q_L^\top (G_t G_t^\top) Q_L$. By induction on $t$ with $C_{L,t_0} = \Lambda = Q_L^\top L_{t_0} Q_L$, $C_{L,t} = Q_L^\top L_t Q_L$.
(b) Orthogonal invariance of the Frobenius norm gives $\|C_{L,t}\|_F = \|Q_L^\top L_t Q_L\|_F = \|L_t\|_F$. Partitioning entries into diagonal ($i=j$) and off-diagonal ($i \neq j$) gives $\|C_{L,t}\|_F^2 = \|\operatorname{diag}(C_{L,t})\|_2^2 + \|C_{L,t} - \operatorname{diag}(C_{L,t})\|_F^2$ *(machine-checked in `SecondOrderProofs.offdiag_frobenius_pythagoras`)*.
(c) $L_t = Q_L C_{L,t} Q_L^\top = (Q_L U) \Lambda (Q_L U)^\top$ with $(Q_L U)^\top (Q_L U) = I_m$. $\blacksquare$

---

## Theorem 3: Coupled Newton-Schulz Convergence Basin, Commutativity Barrier, and BF16 Breakdown $\kappa^*$

**Recurrence.** For SPD $A \succ 0$ and $p = 4$:
$$X_{k+1} = X_k \left(\frac{5}{4} I - \frac{1}{4} M_k\right), \qquad M_{k+1} = \left(\frac{5}{4} I - \frac{1}{4} M_k\right)^4 M_k.$$

**Theorem 3a (Invariant & Quadratic Convergence).** *If $X_0$ commutes with $A$ ($[X_0, A] = 0$) and $M_0 = X_0^4 A$ satisfies $0 \prec M_0 \prec 5 I$ (in particular $\|I - M_0\|_2 < 1$), then:*
1. *The algebraic invariant $X_k^4 A = M_k$ holds for all $k \ge 0$ (machine-checked in `SecondOrderProofs.coupled_newton_inv4_invariant`).*
2. *Writing $E_k = I - M_k$, near $M_k \approx I$ the error contracts quadratically:*
   $$E_{k+1} = I - \left(I + \frac{1}{4} E_k\right)^4 (I - E_k) = \frac{5}{8} E_k^2 + \frac{5}{16} E_k^3 + \frac{15}{256} E_k^4 + \frac{1}{256} E_k^5 = O(\|E_k\|_2^2).$$
3. *Under cold start $c = \|A\|_F \ge \lambda_{\max}(A)$, the smallest eigenvalue of $M_0$ is $\mu_0 \le 1/\kappa(A)$, and each step scales small eigenvalues by $(\frac{5}{4})^4 = \frac{625}{256} \approx 2.4414$, requiring $k = \Theta(\log_{2.4414} \kappa)$ iterations.*

**Theorem 3b (Commutativity Barrier for Naive Warm-Start $p=4$).** *If $X_0 = X_{\text{prev}}$ does not commute with $A$ ($[X_{\text{prev}}, A] \neq 0$) and $M_0 = X_{\text{prev}}^2 A X_{\text{prev}}^2$, then $M_k \to I$ drives $X_k \to X_{\text{prev}} M_0^{-1/4}$, which does NOT equal $A^{-1/4}$ (verified empirically: 9.9% error at $\kappa=10^4$, 17.7% at $\kappa=10^5$).*

**Theorem 3c (BF16 Breakdown Condition Number $\kappa^*$).** *Let $u_{\text{bf16}} = 2^{-8} \approx 3.91 \times 10^{-3}$ be the BF16 unit roundoff. Under cold start $M_0 = A / \|A\|_F$, the smallest eigenvalue satisfies $\lambda_{\min}(M_0) \le 1 / (\kappa \sqrt{d_{\text{eff}}})$. In the coupled update $S_k = \frac{5}{4} I - \frac{1}{4} M_k$, when $\frac{1}{4} \lambda_{\min}(M_0) < u_{\text{bf16}} \cdot \frac{5}{4}$, i.e.,*
$$\kappa \gtrsim \frac{1}{5 u_{\text{bf16}}} \cdot \text{margin} \implies \kappa^*_{\text{bf16}} \sim 10^3\text{--}10^4,$$
*the smallest eigenmodes are absorbed into rounding noise of $\frac{5}{4}I$ and the 4th-power polynomial amplification $(S_k)^4 M_k$ compounds roundoff into catastrophic non-convergence/oscillation (verified empirically: `rel_err = 8.01` at $\kappa = 10^4$ in BF16 vs `8.7e-6` in FP32 and `3.0e-12` in FP64).*

---

## Theorem 4: Commutation-Free Warm-Started Newton-Schulz Inverse (`WS-NS-Inv`) for K-FAC

**Setup.** For K-FAC ($p=1$, inverting $A_\epsilon = A + \epsilon I \succ 0$), Hotelling-Bodewig Newton-Schulz is:
$$X_{k+1} = X_k (2 I - A_\epsilon X_k).$$

**Theorem 4.** *Unlike Coupled Newton for $p=4$, Hotelling-Bodewig requires **no** commutativity between $X_0$ and $A_\epsilon$:*
$$I - A_\epsilon X_{k+1} = I - 2 A_\epsilon X_k + (A_\epsilon X_k)^2 = (I - A_\epsilon X_k)^2.$$
*Furthermore, for any warm start $X_{\text{prev}} \succ 0$, setting $M_{\text{raw}} = A_\epsilon X_{\text{prev}}$, $\rho_{\text{upper}} = \min(\|M_{\text{raw}}\|_\infty, \|M_{\text{raw}}\|_F) \ge \rho(M_{\text{raw}})$ (by Gershgorin's circle theorem and submultiplicativity of the Frobenius norm), and*
$$X_0 = \frac{X_{\text{prev}}}{\max(1,\, \rho_{\text{upper}} / 1.5)}$$
*unconditionally guarantees $0 < \lambda_i(A_\epsilon X_0) \le 1.5 < 2$, hence $\rho(I - A_\epsilon X_0) < 1$ and unconditional quadratic convergence to $A_\epsilon^{-1}$ in $O(\log\log(1/\text{tol}))$ iterations when $A_\epsilon \approx A_{\text{prev}}$.*

**Proof.** Since $A_\epsilon \succ 0$ and $X_{\text{prev}} \succ 0$, $A_\epsilon X_{\text{prev}}$ is similar to the SPD matrix $A_\epsilon^{1/2} X_{\text{prev}} A_\epsilon^{1/2} \succ 0$, so all eigenvalues of $M_{\text{raw}}$ are strictly positive real numbers bounded above by $\rho(M_{\text{raw}}) \le \min(\|M_{\text{raw}}\|_\infty, \|M_{\text{raw}}\|_F) = \rho_{\text{upper}}$. Dividing by $s = \max(1, \rho_{\text{upper}}/1.5)$ ensures every eigenvalue $\lambda_i(A_\epsilon X_0) \in (0, 1.5]$, so $|1 - \lambda_i(A_\epsilon X_0)| < 1$ strictly. Therefore $\|I - A_\epsilon X_k\|_2 \to 0$ quadratically with exact FP64/FP32 parity. $\blacksquare$

---

## Theorem 5: Kronecker State-Memory Wall & Block-Diagonal `max_precond_dim` Scaling

1. **Kronecker vs Full Hessian (`SecondOrderProofs.kronecker_memory_lt_full_hessian`):** For any $m \times n$ layer with $m, n \ge 2$, Kronecker factors require $m^2 + n^2 < (mn)^2$ elements (reducing a $4096 \times 4096$ layer's Hessian from $1.0\text{ PB}$ to $128\text{ MB}$).
2. **Unblocked Memory Wall at $d \ge 4096$:** For an $L$-layer Transformer with 4 attention projections ($d \times d$) and 2 FFN projections ($4d \times d$, $d \times 4d$), storing FP32 $(L, R)$ and $(Q_L, Q_R)$ requires:
   $$\text{Mem}_{\text{Kron}} = L \cdot 4\text{ B} \cdot 2 \cdot \bigl(4(2d^2) + 2(16d^2 + d^2)\bigr) = 336 L d^2 \text{ bytes}.$$
   At $L=32, d=4096$: $168.0\text{ GB}$ Kronecker + $48.0\text{ GB}$ AdamW = **$216.0\text{ GB}$** (2.7x single-H100 80 GiB OOM). At $L=32, d=8192$: **$864.0\text{ GB}$** and $1{,}744.6\text{ s}$ per `eigh` refresh.
3. **Block-Diagonal Reduction (`SecondOrderProofs.block_diagonal_memory_identity`, `block_diagonal_flop_identity`):** Splitting dimension $D = k \cdot b$ into $k$ blocks of size $b = 1024$ reduces factor memory by an exact factor of $k$ ($k b^2 = D^2 / k$) and `eigh` FLOPs by an exact factor of $k^2$ ($k b^3 = D^3 / k^2$). At $d=8192$ ($4d = 32768 \implies k=32$ on FFN, $k=8$ on attention), total Kronecker state drops **$18.67\times$** ($672\text{ GB} \to 36\text{ GB}$) and `eigh` time drops **$490.67\times$** ($1{,}744.6\text{ s} \to 3.56\text{ s}$).
4. **Tikhonov Damping PD & Condition-Number Improvement (`SecondOrderProofs.tikhonov_pd_preservation`, `tikhonov_condition_number_strict_improvement`):** For any $\lambda_{\min} \ge 0$ and $\epsilon > 0$, $\lambda_{\min} + \epsilon > 0$, and for $0 < \lambda_{\min} < \lambda_{\max}$, $\frac{\lambda_{\max} + \epsilon}{\lambda_{\min} + \epsilon} < \frac{\lambda_{\max}}{\lambda_{\min}}$ strictly.
