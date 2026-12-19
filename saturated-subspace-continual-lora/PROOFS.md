# Mathematical Proofs & Formal Verification (`saturated-subspace-continual-lora`)

All 12 core theorems (plus 7 algebraic finite-sum helper lemmas, 19 `theorem` declarations total) are machine-checked in pure **Lean 4.36.0 core** (`Init` only — zero `Mathlib`, zero `sorry`, zero custom axioms) in `saturated-subspace-continual-lora/proofs.lean`.

Verify directly via:
```bash
/usr/bin/lean saturated-subspace-continual-lora/proofs.lean
```

---

## 1. Circuit-Disjoint Orthogonality & `CircuitGuard` Base Invariance

Let the layer input space $\mathbb{R}^d$ be partitioned into $C$ disjoint mechanistic circuits of width $d_c = d / C$. Each task adapter $\Delta W_t \in \mathbb{R}^{d_{\text{out}} \times d}$ is localized by `CircuitGuard` to an active circuit support $S_t \subseteq \{0, \dots, C-1\}$ of size $|S_t| = s < C$ (active width $d_{\text{act}} = s \cdot d_c$) after projecting out the protected base circuit subspace $Q_{\text{base}} \in \mathbb{R}^{d \times r_0}$ via two-pass DGKS right-projection:
$$
\Delta W_t^{\text{guard}} = \Delta W_t (I - Q_{\text{base}} Q_{\text{base}}^\top) \Pi_{S_t}.
$$

### Theorem 1 (`block_disjoint_dot_zero`) & Theorem 2 (`block_disjoint_matvec_zero`)
If $\Delta W$ is supported on circuit mask $S$ ($\Delta W_{i,j} = 0$ for $j \notin S$) and an input $x$ is supported outside $S$ ($x_j = 0$ for $j \in S$), then for every output coordinate $i$:
$$
(\Delta W x)_i = \sum_{j=0}^{d-1} \Delta W_{i,j} x_j = 0.
$$
**Implication:** Tasks residing on disjoint circuit groups are structurally orthogonal without spending any Gram-Schmidt dimensions.

### Theorem 3 (`circuit_guard_base_invariance`) & Theorem 4 (`circuit_sequential_zero_forgetting`)
For any protected base input $x_{\text{base}} \in \operatorname{span}(Q_{\text{base}})$, the projector $P_{\text{base},\perp} = I - Q_{\text{base}} Q_{\text{base}}^\top$ satisfies $P_{\text{base},\perp} x_{\text{base}} = 0$. Therefore:
$$
((W_0 + M P_{\text{base},\perp}) x_{\text{base}})_i = (W_0 x_{\text{base}})_i.
$$
By induction over any sequence of $m$ orthogonalized updates $\{\Delta W^{(t)}\}_{t=0}^{m-1}$ satisfying $\Delta W^{(t)} x = 0$ on every prior protected subspace, cumulative backward forgetting is identically zero:
$$
\left(\left(W_0 + \sum_{t=0}^{m-1} \Delta W^{(t)}\right) x\right)_i = (W_0 x)_i.
$$
Empirically in FP64 (two-pass DGKS), base drift is $\le 3.61 \times 10^{-16}$ and prior-task drift is $\le 7.77 \times 10^{-16}$ across $K = 100$ and $K = 128$ sequential merges.

---

## 2. Subspace Saturation Wall & Dead-End Impossibility Bounds

### Theorem 5 (`pigeonhole_saturation_wall`)
For a single dense orthogonal bank ($M = 1$) protecting $r_0$ base directions and merging $K$ rank-$r$ tasks, once $K \cdot r + r_0 > d$:
$$
\max(0, (d - r_0) - K \cdot r) = 0, \qquad K \cdot r + r_0 - d \ge 1.
$$
At $d = 128, r = 8, r_0 = 12$, saturation occurs after $K_{\max} = \lfloor(128 - 12)/8\rfloor = 14$ tasks; at $K = 128$, $113$ tasks experience zero null-space retention.

### Theorem 6 (`linear_avg_quadratic_energy_collapse`)
Uniform $1/K$ linear task-arithmetic averaging $\Delta W = \frac{1}{K}\sum_{t=1}^K \Delta W_t$ scales task signal amplitude by $1/K$ and signal energy by $1/K^2$. For $K \ge 100$, signal energy collapses by at least $10{,}000\times$ ($16{,}384\times$ at $K = 128$), drowning task activations beneath the full-rank base matrix $W_{\text{base}} x$.

### Theorem 11 (`blind_fixed_rank_still_saturates`)
Even aggressively truncating every adapter to $r_{\text{fixed}} = 1$ in a single matrix still hits saturation whenever $K + r_0 > d$ (at $K = 128, r_0 = 12, d = 128$, $128 + 12 - 128 = 12$ tasks saturate), while destroying $1 - 1/r_{\text{core}} = 75\%$ of multi-mode task energy.

### Theorem 12 (`unprotected_base_bleed_blowup`)
Without `CircuitGuard` base projection, if each task leaks aligned base perturbation $\ge b > 0$ onto Circuit 0, total base perturbation across $K$ tasks is $\ge K \cdot b$, strictly exceeding base classification margin $B$ whenever $K \cdot b > B$ (crushing BaseAcc to `0.00%` for all $K \ge 28$).

---

## 3. Spectral Null-Space Reclamation & Sparse Circuit Bank Bounds

### Theorem 7 (`spectral_reclaim_capacity_gain`) & Theorem 8 (`spectral_tail_energy_bound`)
Given incoming orthogonalized adapter $\Delta W_t^\perp = U \Sigma V^\top$, `NullSpace-SpectralReclaim-Merge` retains the minimal prefix $r_{\text{eff}} \le r$ whose discarded tail satisfies:
$$
\sum_{i > r_{\text{eff}}} \sigma_i^2 \le \varepsilon_{\text{spec}} \sum_{i=1}^r \sigma_i^2 \implies \sum_{i=1}^{r_{\text{eff}}} \sigma_i^2 \ge (1 - \varepsilon_{\text{spec}}) \sum_{i=1}^r \sigma_i^2.
$$
Whenever $r_{\text{eff}} \cdot g \le r$, single-bank orthogonal capacity expands by at least factor $g$ (`14 -> 29` tasks for $r=8, r_{\text{eff}}=4, g=2$). Under flat/isotropic spectra ($\sigma_1 = \dots = \sigma_r$), the energy gate automatically sets $r_{\text{eff}} = r$ so no informative mode is ever dropped.

### Theorem 9 (`sparse_circuit_memory_reduction`) & Theorem 10 (`composed_reclaim_sparse_bank_bound`)
Each sparse circuit bank stores only $d_{\text{out}} \times (s \cdot d_c)$ parameters rather than $d_{\text{out}} \times (C \cdot d_c)$, reducing per-bank memory and active inference FLOPs by exact factor $C / s$ ($4.00\times$ at $C=8, s=2$). Composing sparse circuit banks with spectral reclamation yields tight minimum bank count:
$$
M^* = \left\lceil \frac{K \cdot r_{\text{eff}}}{C_{\text{bank}}} \right\rceil = \frac{K \cdot r_{\text{eff}} + C_{\text{bank}} - 1}{C_{\text{bank}}},
$$
cutting total parameter memory by **`1.93×`** at $K=100$ (`59,392` vs `114,688` floats) and **`1.84×`** at $K=128$ (`75,776` vs `139,264` floats) relative to dense `OrthoMoE-LoRA` while cutting active FLOPs/token by **`4.00×`** (`4,096` vs `16,384`).
