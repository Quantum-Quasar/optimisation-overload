# Proofs: Machine-Checked Affine-Quantization Error-Propagation Certificates

## 1. Exact Layer-Wise Residual MLP Error Recurrence

For an $L$-layer residual MLP $h_{\ell+1} = h_\ell + W_{2,\ell}\,\text{ReLU}(W_{1,\ell} h_\ell)$ with quantized weights $\hat{W}_{1,\ell}, \hat{W}_{2,\ell}$ and activations ($\|\hat{W}_{k,\ell} - W_{k,\ell}\|_\infty \le \epsilon_{Wk,\ell}$, activation rounding error $\le \delta_{ak,\ell}$, activation envelope $\|\hat{h}_\ell\|_\infty \le B_\ell$), since $\text{ReLU}$ is $1$-Lipschitz in $\ell_\infty$:
$$E_{\text{mid},\ell} = \|W_{1,\ell}\|_\infty E_\ell + \epsilon_{W1,\ell} B_\ell + \delta_{a1,\ell},$$
$$E_{\ell+1} = E_\ell + \|W_{2,\ell}\|_\infty E_{\text{mid},\ell} + \epsilon_{W2,\ell} B_{\text{mid},\ell} + \delta_{a2,\ell}.$$
By induction on $\ell$, $\|\hat{h}_\ell - h_\ell\|_\infty \le E_\ell$ holds unconditionally for every input in the envelope.

## 2. Backward Sensitivity-Guided Mixed-Precision Allocation

Defining the downstream amplification factor $S_\ell = \prod_{k=\ell+1}^{L-1} (1 + \|W_{2,k}\|_\infty \|W_{1,k}\|_\infty)$, downgrading the least-sensitive layers (smallest $S_\ell \|W_{2,\ell}\|_\infty \|W_{1,\ell}\|_\infty$) from INT8 to INT4 while re-verifying $E_L \le \tau$ preserves 100% soundness while cutting average bit-width.

## 3. Machine-Checked Lean 4 Theorems (`proofs.lean`)

Verified via `/usr/bin/lean lean4-verified-quant-error-cert/proofs.lean` (`Init` only, 0 `sorry`, 0 custom axioms):
1. `quant_rounding_bound_doubled`
2. `residual_error_nondecreasing`
3. `resLayerStep_mono_err`
4. `resLayerStep_mono_params`
5. `certPropagate_mono_init` (inductive over `List`)
6. `certPropagate_ge_init` (inductive over `List`)
7. `certPropagate_ge_naiveAdditive` (inductive dominance over D1)
8. `naive_additive_unsound_counterexample` (falsifies D1)
9. `certPropagate_append` (block composition law)
10. `sound_cert_implies_budget`
11. `int8_levels_17x_int4`
12. `mixed_prec_bit_savings`
