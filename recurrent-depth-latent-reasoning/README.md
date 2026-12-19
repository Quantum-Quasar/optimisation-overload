# Test-Time Recurrent-Depth Latent-Space Reasoning Loops

## Problem Statement
Scaling test-time compute via explicit chain-of-thought (CoT) tokens expands the KV cache linearly ($O(T + K)$) and attention cost quadratically ($O((T+K)^2)$). Recurrent-depth latent reasoning loops unroll $K$ reasoning steps in-place at a single token position with $O(1)$ KV memory, but require (1) spectral contraction control to prevent exponential norm explosion, and (2) certified adaptive halting to avoid wasting compute on easy queries.

## Pathways Tested
- **Algo 1 (`RecurrentLatentConstantKV`)**: Prelude-core-coda recurrent latent loop with spectral radius $\rho = 0.65$ and in-place rolling KV cache ($1$ reasoning KV slot).
- **Algo 2 (`ContractionCertificateHalting`)**: Exact a-posteriori Banach fixed-point residual certificate ($\frac{\rho}{1-\rho}\|h^{(k)} - h^{(k-1)}\|_2 \le \epsilon$) paired with output KL-stability gating.
- **F1 (`ExplicitCoTLinearKV`)**: Unrolling $K = 32$ reasoning steps as explicit CoT tokens in context.
- **F2 (`UnconstrainedNonContractiveRecurrence`)**: Recurrent core with spectral radius $\rho = 1.25 > 1$.
- **F3 (`FixedDepthBlindUnroll`)**: Running fixed $K_{\max} = 32$ loops on every query without adaptive halting.

## Headline Quantitative Results ($d=32, K_{\max}=32, T=128$, 120 mixed easy/hard queries)
| Pathway | Reasoning KV Slots | Mean Steps | Compute Savings | Fixed-Point Err | Max Norm | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Algo 1: `RecurrentLatentConstantKV`** | `1` ($O(1)$) | `32.000` | `0.00%` | `7.69e-7` | bounded | Converged |
| **Algo 2: `ContractionCertificateHalting`** | `1` ($O(1)$) | `11.383` | **`64.43%`** | `4.27e-4` ($\le 10^{-3}$) | bounded | Certified |
| **F1: `ExplicitCoTLinearKV`** | `32` (**32x** blowup) | `32.000` | `0.00%` | — | — | `1.538x` attn pairs |
| **F2: `UnconstrainedNonContractiveRecurrence`** | `1` | `32.000` | `0.00%` | `Inf` | **`11,836.22`** | **Diverged** |
| **F3: `FixedDepthBlindUnroll`** | `1` | `32.000` | `0.00%` | `7.69e-7` | bounded | **`64.43%` wasted** |

## Reproduction
```bash
/usr/bin/lean recurrent-depth-latent-reasoning/proofs.lean
python3 recurrent-depth-latent-reasoning/verify.py
pytest -q recurrent-depth-latent-reasoning/
```
