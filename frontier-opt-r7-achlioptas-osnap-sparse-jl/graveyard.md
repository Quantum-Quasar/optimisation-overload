# Graveyard — Rejected Sparse-JL Designs & Quantitative Failure Modes

All four failure modes below are deterministically reproduced by `sim.probe_graveyard_failures()` and asserted in `verify.py` and `test_osnap_jl.py`.

## G1. `[NOT PROMISING]` CountSketch (`s = 1` nonzero/column) on Sparse / Spiky Heavy-Hitter Vectors
- **Failure Mechanism:** With only $s = 1$ hash bucket per column, two 1-sparse basis/outlier vectors $e_i, e_j$ collide in the same bucket with probability $1/k$. By the birthday paradox, across $N = 64$ orthogonal 1-sparse vectors in $k = 64$ rows, same-sign collisions are virtually guaranteed, collapsing $\|S(e_i - e_j)\|^2$ to $0$ (100% distance distortion) and flipping $\langle Se_i, Se_j \rangle$ from $0$ to $\pm 1$.
- **Measured Breakage (`N = 64` 1-sparse basis vectors, `d = 256`, `k = 64`):**
  - CountSketch (`s = 1`): `max_pair_dist = 1.000` (**100% distance collapse**), `max_ip_err = 1.000`.
  - Kane-Nelson Block-OSNAP (`s = 8`): `max_pair_dist = 0.500`, `max_ip_err = 0.500` (eliminates total collapse while keeping `8×` sparsity).

## G2. `[NOT PROMISING]` Unscaled Achlioptas (`1 / sqrt(k)` instead of `sqrt(3 / k)`)
- **Failure Mechanism:** Because $2/3$ of Achlioptas ternary entries are zero, $\mathbb{E}[r_{ij}^2] = 1/3$. Omitting the $\sqrt{3}$ variance-restoration factor biases every projected squared norm and inner product downward by $3\times$.
- **Measured Breakage (`N = 64, d = 1024, k = 256`):**
  - `mean_norm_ratio = 0.3342` (**66.6% systematic norm shrinkage**), `max_vec_norm_dist = 0.7340`.
- **Formal Counterpart:** `achlioptas_ternary_unbiased_sq_norm` in `proofs.lean` proves exact unbiasedness requires the factor `3` in `3 * (r1 * x1 + r2 * x2)^2`.

## G3. `[NOT PROMISING]` Unsigned `{0, +1}` OSNAP (Omitting Rademacher Signs)
- **Failure Mechanism:** Without independent $\pm 1$ Rademacher signs, cross terms $\sum_{i \ne j} \sigma_i \sigma_j x_i x_j$ no longer cancel in expectation ($\mathbb{E}[\sigma_i \sigma_j] = 1$ instead of $0$). On non-negative vectors such as ReLU activations or attention probability distributions, colliding coordinates add constructively and explode the projected norm.
- **Measured Breakage (`N = 32` positive half-normal vectors, `d = 2048, k = 256, s = 16`):**
  - `mean_norm_ratio = 82.62×` (**82.6× norm explosion**), `max_vec_norm_dist = 83.60`.
- **Formal Counterpart:** `rademacher_pair_unbiased_sq_norm` and `osnap_s_blocks_unbiased_sq_norm` in `proofs.lean`.

## G4. `[NOT PROMISING]` Materializing OSNAP as a Dense Matrix (`S_dense @ X.T`)
- **Failure Mechanism:** Storing a sparse OSNAP matrix as a dense `k × d` floating-point array and running dense GEMM multiplies by zero on $(1 - s/k)$ of all entries, completely erasing the algorithmic sparsity speedup.
- **Measured Breakage (`k = 320, d = 4096, s = 16`):**
  - Dense GEMM touches **1,310,720** entries per vector vs **65,536** nonzeros in sparse OSNAP — **95.0% zeros** (**20.0× wasted nonzeros**, **39.8× wasted FLOPs**).
- **Formal Counterpart:** `osnap_concrete_20x_flop_reduction` and `osnap_total_flops_strictly_less_dense_2kd` in `proofs.lean`.
