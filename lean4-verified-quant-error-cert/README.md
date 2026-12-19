# Machine-Checked Lean 4 Affine-Quantization Error-Propagation Certificates

Computes and formally certifies sound $\ell_\infty$ fixed-point/affine-quantization error-propagation bounds across 4–8 layer residual MLP blocks, paired with a 12-theorem pure Lean 4.36.0 inductive proof suite.

## Pathways Tested
- **Novel Algorithm 1 (`Exact-Affine-Interval-Certifier`)**: Exact sound layer-wise residual error certificate using $\ell_\infty$ operator norms and activation magnitude envelopes (`100%` sound, `>= 2.5x` tighter than coarse global product bounds).
- **Novel Algorithm 2 (`Sensitivity-Guided-MixedPrec-CertAlloc`)**: Backward-sensitivity INT4/INT8 allocator cutting average bit-width by `>= 15%` below uniform INT8 while preserving a `100%` sound certificate under budget $\tau$.
- **Dead End D1 (`Naive-Additive-Error-NoLipschitz`)**: Sums activation rounding errors while ignoring matrix-norm amplification — **UNSOUND** (falsified on all workloads).
- **Dead End D2 (`Uniform-INT4-Uncertified`)**: Uniform INT4 across all layers violates the certified error budget by `>= 2.0x`.
- **Dead End D3 (`Loose-Submult-GlobalMaxNorm`)**: Global worst-case product bound is `>= 2.5x` too loose, rejecting valid quantized deployments.

## Reproduction
```bash
python3 lean4-verified-quant-error-cert/verify.py
pytest -q lean4-verified-quant-error-cert/
/usr/bin/lean lean4-verified-quant-error-cert/proofs.lean
```
