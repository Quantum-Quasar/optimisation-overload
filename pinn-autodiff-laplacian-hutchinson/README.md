# `pinn-autodiff-laplacian-hutchinson/` — Taylor-Mode Autodiff & Control-Variate Hutchinson PINNs

Wave 41–42 Scientific AI Lab investigating high-dimensional PDE Laplacian evaluation for Physics-Informed Neural Networks ($d = 32\text{--}256$, $B = 4096$).

## Problem Statement
Computing the Laplacian $\Delta u_\theta(x) = \operatorname{tr}(H_u(x))$ via reverse-over-reverse autodiff scales as $O(d^2)$ memory and $O(d)$ backward passes. Naive stochastic Hutchinson with $M=1$ Gaussian probes suffers massive diagonal variance AND biases the squared PDE residual $(\hat{\Delta u} - f)^2$ by $+\operatorname{Var}(\hat{\Delta u})$.

## Pathways Tested
- **`TaylorMode-Jet2-Laplacian` (`[PROMISING]`):** Single-pass 2nd-order Taylor-jet forward propagation with `0.000e+00` FP64 parity and $O(1)$ Hessian memory.
- **`ControlVariate-Rademacher-SDGD` (`[PROMISING]`):** Orthogonal control-variate Taylor-jet probes + double-sampling unbiased squared residual (`6,871.2x` lower variance, `0.0123` vs `348.89` MSE bias, `19.2x` B200 speedup at $d=256$).
- **`Naive-Dense-Hessian-RevOverRev` (`[NOT PROMISING]`):** `1.07 GB` Hessian HBM footprint (`>120x` larger) and `19.2x` slower.
- **`Vanilla-Gaussian-Hutchinson-M1` (`[NOT PROMISING]`):** `349.39` variance and `348.89` squared-residual MSE bias.
- **`Finite-Difference-Stencil-FP32` (`[NOT PROMISING]`):** `2d+1` evals + `36.30%` FP32 cancellation error.

## Reproduction
```bash
/usr/bin/lean pinn-autodiff-laplacian-hutchinson/proofs.lean
python3 pinn-autodiff-laplacian-hutchinson/verify.py
pytest -q pinn-autodiff-laplacian-hutchinson/
```
