# MoE Expert Shared-Base + Low-Rank Delta Factorization (`SharedBase-DeltaSVD`)

Pure algorithmic redundant-computation elimination and weight compression for top-$k$ Mixture-of-Experts (MoE) layers.

## Core Algebraic Identity

Decompose each expert weight matrix $W_e \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$ into a shared full-rank base $W_{\text{base}} = \frac{1}{E}\sum_{e=1}^{E} W_e$ plus a rank-$r$ expert-specific delta $U_e V_e^\top$ ($U_e \in \mathbb{R}^{d_{\text{in}} \times r}, V_e \in \mathbb{R}^{d_{\text{out}} \times r}$). For any token $x$ routed to top-$k$ experts with gates $g_e$:

$$\sum_{e \in \text{top-}k} g_e \big(x (W_{\text{base}} + U_e V_e^\top)\big) = \left(\sum_{e \in \text{top-}k} g_e\right)(x W_{\text{base}}) + \sum_{e \in \text{top-}k} g_e \big((x U_e) V_e^\top\big)$$

When gates are softmax-normalized ($\sum_{e \in \text{top-}k} g_e = 1$), $x W_{\text{base}}$ is computed **once** per token instead of $k$ times—eliminating $(k-1)$ full-rank expert GEMMs per token and reducing active decode HBM weight traffic and total parameter storage whenever:

$$k r (d_{\text{in}} + d_{\text{out}}) < (k - 1) d_{\text{in}} d_{\text{out}} \quad\text{(FLOP \& HBM crossover)}$$

## Lean 4 Formal Theorem Inventory (`proofs.lean`)

Verified with `/home/spark/.elan/bin/lean proofs.lean` (Lean 4.37.1, pure `Init` only — zero `Mathlib`, zero `sorry`, zero custom `axiom`s):

1. `distributive_base_factoring_list`: Exact distributive factoring of $W_{\text{base}}$ out of arbitrary weighted top-$k$ sums.
2. `unit_gate_simplification_list`: Exact unit-gate reduction ($\sum g_e = 1 \implies (x W_{\text{base}}) + \sum g_e \delta_e$).
3. `scaled_gate_simplification_list`: Exact scaled-gate identity for unnormalized (e.g., sigmoid) routers.
4. `redundant_gemm_elimination`: Exact $(k-1)$ full-rank GEMM elimination identity.
5. `flop_dominance_crossover`: Strict FLOP dominance iff $k r (d_{\text{in}} + d_{\text{out}}) < (k - 1) d_{\text{in}} d_{\text{out}}$.
6. `flop_crossover_failure_regime`: Converse proof that violating the crossover makes factored MoE strictly slower.
7. `memory_compression_crossover`: Strict parameter compression across $E$ experts iff $E r (d_{\text{in}} + d_{\text{out}}) < (E - 1) d_{\text{in}} d_{\text{out}}$.
8. `hbm_decode_bandwidth_savings`: Strict batch-1 decode HBM weight-traffic reduction under the FLOP crossover.
9. `low_rank_projection_associativity`: Exact algebraic equivalence of $(x U_e) V_e^\top$ vs $x (U_e V_e^\top)$ reducing cost from $O(d_{\text{in}} d_{\text{out}})$ to $O(r (d_{\text{in}} + d_{\text{out}}))$.
10. `mean_base_minimizes_frobenius_two`: Optimality of the arithmetic mean base in Frobenius norm.
11. `zero_rank_exact_k_fold_speedup`: Exact $k\times$ speedup limit at $r = 0$.
12. `savings_grow_with_expert_count`: Parameter savings grow strictly with expert count $E$ whenever $r(d_{\text{in}} + d_{\text{out}}) < d_{\text{in}} d_{\text{out}}$.

## Verified Metrics (`sim.py`, `verify.py`)

### 1. Exact Algebraic Equivalence ($E=16, k=4, d=128, r=16$, FP64)

| Routing Mode | Max Abs Error | Relative L2 Error |
| :--- | :---: | :---: |
| Softmax ($\sum g_e = 1$, unit base) | `3.33e-15` | `4.10e-16` |
| Sigmoid ($\sum g_e \neq 1$, scaled base) | `9.77e-15` | `< 1e-14` |
| Sigmoid (unscaled bug — rejected) | `8.284` | `59.51%` |

### 2. FLOP, Active Decode HBM Bandwidth & Parameter Compression ($d_{\text{in}} = d_{\text{out}} = 4096$, BF16)

| Config $(E, k, r)$ | FLOP & HBM Cut | FLOP Speedup | Active HBM (Dense $\to$ Factored) | Param Compression |
| :--- | :---: | :---: | :---: | :---: |
| $(8, 2, 256)$ | `37.50%` | `1.600x` | `64.0 MB -> 40.0 MB` | `4.000x` |
| $(16, 4, 256)$ | `62.50%` | `2.667x` | `128.0 MB -> 48.0 MB` | `5.333x` |
| $(32, 6, 256)$ | `70.83%` | `3.429x` | `192.0 MB -> 56.0 MB` | `6.400x` |
| $(64, 8, 256)$ | `75.00%` | `4.000x` | `256.0 MB -> 64.0 MB` | `7.111x` |
| $(64, 8, 512)$ | `62.50%` | `2.667x` | `256.0 MB -> 96.0 MB` | `3.765x` |
| $(16, 2, 1280)$ *(violation)* | `-12.50%` | `0.889x` | `64.0 MB -> 72.0 MB` | `1.455x` |

### 3. Correlated Expert SVD Approximation ($E=16, k=4, d=256$, true delta rank 16)

| Rank $r$ | Compression | FLOP Cut | SharedBase-DeltaSVD Frob / Cos | Naive Ind. SVD Frob / Cos | First-Expert Base Frob |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `4` | `10.667x` | `71.88%` | `0.2133 / 0.9902` | `0.9189 / 0.3243` | `0.3513` |
| `8` | `8.000x` | `68.75%` | `0.1594 / 0.9931` | `0.8877 / 0.4464` | `0.2707` |
| `16` | `5.333x` | `62.50%` | `0.0940 / 0.9957` | `0.8340 / 0.5493` | `0.1756` |
| `32` | `3.200x` | `50.00%` | `0.0646 / 0.9980` | `0.7375 / 0.6764` | `0.0164` |

## Reproduction

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
