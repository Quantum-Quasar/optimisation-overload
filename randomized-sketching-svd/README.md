# Randomized Sketching & SVD (`randomized-sketching-svd/`)

Empirical and mathematical benchmark suite for **Randomized Numerical Linear Algebra (RandNLA)** sketching applied to AI compute compression (Audit Section 5.4, with reductions to KV-cache compression in Section 3.1 and GaLore gradient projection in Section 4.3).

## Contents
- `sketches.py`: Exact Truncated SVD (Eckart–Young oracle), normalized Fast Walsh-Hadamard Transform (`fwht_last_axis`), Subsampled Randomized Hadamard Transform (`srht_sketch_right`), sparse $O(\text{nnz})$ `countsketch_right`, `gaussian_sketch_right`, Halko–Martinsson–Tropp (HMT) Randomized SVD with QR-stabilized power iterations (`hmt_randomized_svd`), HMT theoretical error bounds (Theorems 10.5, 10.6, Corollary 10.10), and exact / RandNLA-approximate column leverage scores.
- `workloads.py`: Four reproducible AI-compute benchmark suites:
  1. **KV-Cache Low-Rank Sketching**: Power-law spectral decay $\sigma_i = i^{-\alpha}$ ($\alpha \in \{0.5, 1.0, 2.0\}$) across $q \in \{0, 1, 2\}, p \in \{0, 8, 16\}$ + sparse needle/outlier key collision stress test.
  2. **Gradient / GaLore Subspace Projection**: Multi-step drifting low-rank gradient trajectory with stochastic mini-batch noise comparing Exact SVD, HMT ($q=0,1,2$), Warm-Started Subspace Iteration ($q=1$), and Stale Frozen projectors.
  3. **Attention-Score Matrix Sketching & Leverage-Score Sampling**: Low-coherence ($\mu=3.22$) vs. high-coherence attention-sink ($\mu=32.00$) regimes evaluating both subspace recovery $\|P - QQ^TP\|_F/\|P\|_F$ and attention-output matmul $\|PV - (PS)(S^TV)\|_F/\|PV\|_F$.
  4. **Wall-Clock Speedup & Hardware Crossover**: Dense ($128^2$ to $1024^2$) BLAS3 GEMM vs. SRHT butterfly overhead and sparse ($2048^2$, `0.5%` density) CountSketch $O(\text{nnz})$ dominance.
- `run_benchmarks.py`: Executes all suites and prints formatted summary tables.
- `verify.py`: Deterministic pytest contract (`6/6 PASS`, `<12s`).
- `claim.json`: Machine-readable verified metrics and reproduction contract.

## Quickstart & Verification
```bash
python3 -m pytest -q verify.py
python3 run_benchmarks.py
```

## Key Verified Findings
- **HMT Power Iterations ($q \in \{1, 2\}, p \in \{8, 16\}$)**: On slow-decay KV spectra ($\alpha=0.5$), `q=0` suffers `1.71×–2.35×` spectral excess over Eckart–Young, whereas `q=2, p=16` hits `1.0010×` Frobenius and `1.0008×` spectral excess (`<0.1%` gap) while running `42.9×–70.3×` faster than Exact SVD at `1024×1024`.
- **KV Needle/Outlier Preconditioning**: Unpreconditioned CountSketch suffers `72.0%` needle-failure rate (`mean_err = 0.300`) due to birthday-paradox hash collisions (`73.1%` theoretical probability at $r=8, s=24$). Single-pass $O(\text{nnz})$ row-norm heavy-hitter preconditioning eliminates collisions (`0.0%` failure, `mean_err < 1e-4`), matching Exact SVD.
- **Warm-Started GaLore Subspace Iteration**: Reusing the prior oversampled basis $Q_{t-\Delta}$ with `q=1` achieves `97.9%` of Exact SVD subspace alignment (`0.5078` vs `0.5189`) at `4.02×` speedup, outperforming cold-start `hmt_q1_p8` (`0.4942`) and avoiding `hmt_q0_p8` noise-tail degradation (`0.3014`).
- **Attention Coherence Regime Split**: On high-coherence attention ($\mu=32.00$), Uniform column sampling fails on both subspace (`0.646` at `s=64`) and `PV` matmul (`2.329`). **SRHT** wins subspace recovery (`0.006`, `108×` better than Uniform) via Hadamard coherence flattening, whereas **Fast Approx Leverage-Score Sampling** (`TVD = 0.0516` vs exact) wins `PV` matmul (`0.507`, `4.6×` better than Uniform and `5.1×` better than SRHT) by avoiding cross-term variance from mixing all dense rows of $V$.
- **BLAS GEMM vs. SRHT / CountSketch Crossover**: On dense matrices up to `1024×1024` ($k=16, p=8$), unfused SRHT butterfly passes are `6.0×–25.7×` slower than BLAS3 `dgemm` Gaussian JL; on sparse `2048×2048` (`0.5%` density), CountSketch is `1.7×` faster than Gaussian and `443.3×` faster than SRHT.
