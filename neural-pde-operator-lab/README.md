# Neural PDE Operator Lab (`neural-pde-operator-lab/`)

Deterministic NumPy/SciPy scientific ML benchmark and H100/B200 hardware roofline simulator comparing **Fourier Neural Operators (FNO)** against **2/3-Rule Dealiased FNO**, **Factorized F-FNO & Tucker-FNO**, **Spectral + Local Hybrid Operators**, and **Geometric Multigrid V-Cycle / Hybrid Preconditioned Krylov (PCG)** solvers across resolutions $N \in \{32, 64, 128, 256, 512\}$.

## Quick Verification

```bash
python3 neural-pde-operator-lab/verify.py && pytest -q neural-pde-operator-lab/tests/
```

Deterministic runtime: `~13.3s` (`< 20s` budget), zero external downloads or stochastic drift.

## Modules
- `pde_benchmarks.py`: Ground-truth deterministic solvers for 1D Viscous Burgers (Integrating-Factor RK2 with exact exponential diffusion + 2/3 dealiasing), 2D High-Contrast Darcy Elliptic PDE (5-pt finite volume + `spsolve`), and 2D Navier-Stokes Vorticity (Crank-Nicolson / Heun + 2/3 dealiasing).
- `operators.py`: Activation aliasing analyzer (`GeLU`, `ReLU`, `u^2`), trainable `FNO1D` (`vanilla`, `dealiased`, `hybrid`) with verified analytical backprop (finite-difference parity `< 1e-6`), exact 2D/3D spectral weight memory calculator, and HOSVD Tucker / Factorized F-FNO 2D Navier-Stokes retention benchmark.
- `multigrid_hybrid.py`: Cell-centered 2D Geometric Multigrid V-cycle preconditioner, unpreconditioned CG, spectral-only PCG, and hybrid spectral+local smoother PCG on high-contrast 2D Darcy ($12\times$ permeability jump).
- `roofline.py`: Closed-form H100-SXM5 & B200-SXM roofline model for 2D/3D cuFFT + IFFT multi-pass transposes, spectral batched complex GEMM, Vanilla FNO, Factorized F-FNO, local $3\times 3$ implicit-GEMM conv, and Multigrid V-cycle stencils, plus exact crossover solvers $C^*(N)$ and $N^*(C)$.
- `experiments.py` & `verify.py`: End-to-end deterministic experiment runner and verification contract.
- `tests/test_neural_pde.py`: 10 pytest unit, conservation, gradient-parity, exact-convergence, and roofline-identity tests.
