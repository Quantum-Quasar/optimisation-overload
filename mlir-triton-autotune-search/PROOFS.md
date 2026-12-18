# Mathematical Proofs & Complexity Analysis: `mlir-triton-autotune-search`

All 8 core theorems below are machine-checked in pure **Lean 4.36.0 core** (`Init` only, zero `Mathlib`, `0 sorry`, `0` custom axioms) in `mlir-triton-autotune-search/proofs.lean`. Verify via:

```bash
/usr/bin/lean mlir-triton-autotune-search/proofs.lean
```

---

## 1. Schedule Space & Factored Tensor Decomposition

Let the MLIR/Triton kernel schedule space be the 7-dimensional Cartesian product:

$$\mathcal{S} = \mathcal{B}_M \times \mathcal{B}_N \times \mathcal{B}_K \times \mathcal{W} \times \mathcal{P} \times \mathcal{Z} \times \mathcal{K}_{\text{split}}$$

where $|\mathcal{B}_M|=5$, $|\mathcal{B}_N|=5$, $|\mathcal{B}_K|=4$, $|\mathcal{W}|=5$ (`num_warps`), $|\mathcal{P}|=7$ (`num_stages`), $|\mathcal{Z}|=5$ (`swizzle`), and $|\mathcal{K}_{\text{split}}|=4$ (`split_k`), giving $|\mathcal{S}| = 70{,}000$.

**Key structural factorization:** Hardware capacity constraints (SMEM bytes, per-thread registers, per-SM register file, Blackwell TMEM columns, and WGMMA/UMMA warp-group alignment) depend **exclusively** on the 5-tuple base subspace

$$\mathcal{S}_{\text{base}} = \mathcal{B}_M \times \mathcal{B}_N \times \mathcal{B}_K \times \mathcal{W} \times \mathcal{P}, \qquad |\mathcal{S}_{\text{base}}| = 3{,}500 = \frac{|\mathcal{S}|}{20}.$$

Thus Stage 1 and Stage 2a of `HardwareCliff-ParetoPruner` execute in $O(|\mathcal{S}|/20)$ vectorized operations before expanding only surviving base tuples across $\mathcal{Z} \times \mathcal{K}_{\text{split}}$.

---

## 2. Constraint-Pruning Soundness (Theorems 1–3)

### Theorem 1 (`smem_cliff_pruning_sound`)
On Hopper H100-SXM5 (SM90) and Blackwell B200-SXM (SM100), per-SM shared memory capacity is exactly $228 \times 1024 = 233{,}472\text{ B}$. For any GEMM/MoE schedule with ring-buffer + epilogue/barrier footprint

$$\text{SMEM}(c) = S \cdot (B_M B_K + B_N B_K) \cdot b_{\text{elem}} + \text{overhead},$$

if $\text{SMEM}(c) > 233{,}472$, then $\neg(\text{SMEM}(c) \le 228 \cdot 1024)$. Pruning $c$ eliminates strictly hardware-infeasible schedules with **zero false negatives**.

### Theorem 2 (`register_cliff_and_hopper168_sound`)
1. Every CTA with $w$ warps ($32w$ threads) and $r$ registers/thread must satisfy $r \cdot 32w \le 65{,}536$ and $r \le 255$. Any schedule violating either inequality is hardware-infeasible.
2. On Hopper SM90 without TMEM, a CTA with $w \ge 12$ warps ($384+$ threads) hits the uniform warp-group RF cliff at $\lfloor 65{,}536 / 384 \rfloor_8 = 168$ registers/thread: any $r > 168$ incurs strictly positive spills $r - 168 > 0$ into local memory.

### Theorem 3 (`wgmma_warp_group_pruning_sound`)
Hopper `wgmma.mma_async` and Blackwell `tcgen05.mma` operate on 128-thread warp groups (`4` warps). Any schedule with $w < 4$ has $32w < 128$ threads and is strictly ISA-invalid.

---

## 3. Pareto-Dominance & Certified Upper-Bound Completeness (Theorems 4–6)

### Theorem 4 (`pareto_dominance_elimination_complete`)
Let $S$ be any finite list of schedule indices with true performance function $f: \mathbb{N} \to \mathbb{N}$. If $b \in S$ ($b \ne d$) dominates $d$ ($f(d) \le f(b)$), then removing $d$ from $S$ preserves the exact global optimum:

$$\max_{c \in S \setminus \{d\}} f(c) = \max_{c \in S} f(c).$$

By induction, iteratively eliminating any chain of strictly or weakly dominated schedules preserves the exact oracle peak.

### Theorem 5 (`upper_bound_filter_preserves_oracle`)
Suppose the true achieved throughput satisfies $f(c) \in [\alpha \mu_0(c), \beta \mu_0(c)]$ for every feasible schedule $c$ (in our silicon residual model, $\alpha = 0.85, \beta = 1.15$), where $\mu_0(c)$ is the physics-informed analytical roofline prior. Let $a^* = \arg\max_c \mu_0(c)$ with certified lower bound $L_{a^*} = \alpha \mu_0(a^*) \le f(a^*)$, and let $U(c) = \beta \mu_0(c) \ge f(c)$. Then every pruned schedule $c$ with $U(c) < L_{a^*}$ satisfies:

$$f(c) \le U(c) < L_{a^*} \le f(a^*).$$

Hence no pruned schedule can achieve the global maximum; the exact oracle is guaranteed to survive in the frontier $\mathcal{F} = \{c \in \mathcal{S}_{\text{valid}} : U(c) \ge L_{a^*}\}$.

### Theorem 6 (`stage_monotonicity_dominance`)
In a circular SMEM ring buffer with $S \ge 1$ stages, $(S - 1)$ K-iterations overlap TMA memory latency $t_{\text{mem}}$ against per-iteration compute latency $t_{\text{comp}}$. Once $t_{\text{mem}} \le (S - 1) t_{\text{comp}}$, any larger stage count $S' > S$ yields identical zero stall ($\max(0, t_{\text{mem}} - (S'-1)t_{\text{comp}}) = 0$) while strictly increasing SMEM usage ($S' \cdot b_{\text{tile}} > S \cdot b_{\text{tile}}$), strictly dominating $S'$ on SMEM/occupancy.

---

## 4. Wave-Quantization Tail-Effect Bounds (Theorem 7)

### Theorem 7 (`wave_quantization_tail_bound`)
Let $T_{\text{cta}} > 0$ be the total CTA count (`T_out * split_k`) and $C_{\text{gpu}} = N_{\text{SM}} \cdot \text{occ} > 0$ be the GPU's concurrent CTA capacity. With wave count $W = \lceil T_{\text{cta}} / C_{\text{gpu}} \rceil = \lfloor (T_{\text{cta}} + C_{\text{gpu}} - 1) / C_{\text{gpu}} \rfloor$:

1. **Exact Wave Sandwich:** $T_{\text{cta}} \le W \cdot C_{\text{gpu}} < T_{\text{cta}} + C_{\text{gpu}}$.
2. **1-CTA Overflow Cliff:** At $T_{\text{cta}} = C_{\text{gpu}} + 1$, $W = 2$ and idle GPU slot waste is $W \cdot C_{\text{gpu}} - T_{\text{cta}} = C_{\text{gpu}} - 1$, collapsing wave efficiency $\eta_{\text{wave}} = (C_{\text{gpu}} + 1) / (2 C_{\text{gpu}}) \to 50\%$ as $C_{\text{gpu}}$ grows.

This explains Dead End D2: pure FLOPs-only analytical models ignore $W$ and routinely select tiles landing just above $C_{\text{gpu}}$ (losing up to 50% throughput).

---

## 5. Sample-Complexity & Search-Cost Reduction (Theorem 8)

### Theorem 8 (`sample_complexity_pruning_reduction`)
When `HardwareCliff-ParetoPruner` prunes $\ge 95\%$ of schedules ($20 F \le N$, where $F = |\mathcal{F}|$) and `FeasibleRoofline-BO` runs with evaluation budget $0 < B \le 14$:

1. At least $19 F$ schedules are eliminated analytically before any GPU kernel launch.
2. For $N \ge 70{,}000$, GPU kernel evaluations drop by at least $\lfloor N / B \rfloor \ge 5{,}000\times$ compared to exhaustive grid search.

### Residual GP-BO Complexity & Operating Regime
- **Pruner complexity:** $O(N / 20 + |\mathcal{S}_{\text{surv}}|)$ vectorized CPU ops.
- **GP-BO complexity:** At step $t \le B = 14$, Cholesky factorization of $K_{oo} \in \mathbb{R}^{t \times t}$ is $O(t^3)$ ($\le 14^3 = 2{,}744$ ops) and frontier acquisition evaluation is $O(t \cdot F)$ ($\le 14 \times 1{,}200 = 16{,}800$ ops).
- **Exact `breaks_at` boundary:** Theorem 5 relies on the certified residual band $[\alpha, \beta] = [0.85, 1.15]$. If an adversarial silicon pathology (e.g., an unmodeled 2x shared-memory bank-conflict spike outside $[0.85, 1.15]$) violates $f(c) \le \beta \mu_0(c)$, the upper-bound filter could drop the true oracle unless $\beta$ is widened proportionally.
