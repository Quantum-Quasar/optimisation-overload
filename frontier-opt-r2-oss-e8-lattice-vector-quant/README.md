# Incoherence-Processed E8 Lattice Vector Quantization (`frontier-opt-r2-oss-e8-lattice-vector-quant`)

OSS extraction and formal verification of **Incoherence-Processed E8 Lattice Vector Quantization** at **2 bits/weight**, synthesizing techniques from:
- **`Cornell-RelaxML/quip-sharp`** (`lib/utils/matmul_had.py`, `lib/codebook/latticee8_padded12.py`): Two-sided Randomized Hadamard Transform (RHT) incoherence processing $W' = H_L D_L W D_R H_R$ paired with the 8D `E8P` ($E_8$ padded) 2-bit codebook (`256` unsigned base entries $\times 2^7$ even-parity signs $\times 2$ shifts $= 2^{16}$ codewords = 2.0 bpw).
- **`ggml-org/llama.cpp`** (`ggml/src/ggml-quants.c`, `dequantize_row_iq2_xxs` / `quantize_row_iq2_xxs_impl`): True 2-bit `IQ2_XXS` 8-weight lattice blocks indexing an 8-bit unsigned grid (`iq2xxs_grid[256]`) and 7-bit even-parity sign mask (`ksigns_iq2xs[128]`), exploiting $D_8 / E_8$ parity to eliminate the 8th sign bit.

## Algorithm Overview

1. **Two-Sided Hadamard Incoherence (`sim.py`):**
   $$W' = H_L D_L W D_R H_R, \qquad \hat{W} = D_L H_L \hat{W}' H_R D_R$$
   where $H_L, H_R$ are normalized $O(N \log N)$ Fast Walsh-Hadamard Transforms ($H^T = H, H^2 = I$) and $D_L, D_R$ are diagonal random $\pm 1$ sign flips. This preserves Frobenius norm ($\|W'\|_F = \|W\|_F$) while driving outlier incoherence $\mu(W) = \frac{\sqrt{mn}\|W\|_\infty}{\|W\|_F}$ down by **7.41×** (`32.477 -> 4.380`).
2. **Exact Conway-Sloane $O(1)$ Nearest-Point $E_8$ Decoder (`decode_d8`, `decode_e8`):**
   Since $E_8 = D_8 \cup (D_8 + \tfrac{1}{2}\mathbf{1})$, exact nearest-point quantization decodes into $D_8$ (round to $\mathbb{Z}^8$, flip the single largest-error coordinate if $\sum z_i$ is odd) and $D_8 + \tfrac{1}{2}\mathbf{1}$, selecting the closer coset in $O(1)$ time per 8-vector.
3. **Strict $\le 2.0$ bpw Spherical Codebook:**
   Restricting to the $E_8$ ball $\|q\|_2^2 \le 10$ yields $1 + 240 + 2160 + 6720 + 17520 + 30240 = 56{,}881 < 2^{16}$ exact $E_8$ lattice points (**1.9745 bpw** $\le 2.0$ bpw).

## Empirical Results (`python3 sim.py`, $256 \times 256$ matrices)

### Benchmark A — Isotropic Gaussian $\mathcal{N}(0, 1)$
| Method (2 bits/weight) | MSE | SQNR (dB) | Gain vs Lloyd-Max |
| :--- | :---: | :---: | :---: |
| Scalar Uniform (Min-Max) | 0.924919 | 0.365 | -8.914 dB |
| Scalar Uniform (Opt Clip) | 0.120319 | 9.222 | -0.057 dB |
| Scalar Lloyd-Max (Optimal 1D) | 0.118749 | 9.279 | 0.000 dB |
| **E8 Lattice VQ (1.975 bpw)** | **0.099010** | **10.069** | **+0.790 dB** |

### Benchmark B — Outlier-Heavy LLM-Style Matrix (0.5% $15\times\sigma$ outliers)
- RHT invertibility Frobenius error: `1.08e-13` | Frobenius norm relative error: `1.47e-16`
- Incoherence $\mu(W)$: `32.477 -> 4.380` (**7.41× reduction**)

| Method (2 bits/weight) | MSE | SQNR (dB) | Gain vs Raw Lloyd-Max |
| :--- | :---: | :---: | :---: |
| Scalar Uniform (Min-Max, Raw) | 207.523695 | -19.614 | -22.457 dB |
| Scalar Lloyd-Max (Raw) | 1.178558 | 2.843 | 0.000 dB |
| E8 Lattice VQ (Raw, no RHT) | 0.955988 | 3.752 | +0.909 dB |
| RHT + Scalar Lloyd-Max | 0.266829 | 9.294 | +6.451 dB |
| **RHT + E8 Lattice VQ (QuIP#/IQ2)** | **0.221674** | **10.099** | **+7.256 dB** |

100% of quantized 8-vectors pass exact $E_8$ membership (`2*E8 ⊂ Z^8`, uniform parity, $\sum u_i \equiv 0 \pmod 4$) and $\|q\|_2^2 \le 10$.

## Formal Verification (`proofs.lean`)

Pure Lean 4 `Init` (0 `Mathlib`, 0 `sorry`, 0 custom `axiom`s) proving **10 main theorems** (plus 5 private arithmetic helpers):
1. `zero8_inTwoE8`, `neg8_inTwoE8`, `add8_inTwoE8`: exact lattice group closure of $2 E_8 \subset \mathbb{Z}^8$.
2. `normSq_nonneg`, `twoE8_min_normSq_ge_8`, `twoE8_min_normSq_tight_both_cosets`: every nonzero $v \in 2 E_8$ has $\|v\|_2^2 \ge 8$ (tight in both cosets, giving $d_{\min}^2(E_8) = 2$).
3. `e8_packing_advantage_and_2bit_ball_bound`: $2^4 = 16\times$ sphere-packing density over $\mathbb{Z}^8$ and exact $56{,}881 < 2^{16}$ 2-bit ball bound.
4. `hadamard_butterfly_normSq`, `signFlip8_preserves_normSq`, `frobNormSq_preserved_by_isometry`: exact algebraic Frobenius-norm conservation under Hadamard & sign-flip incoherence transforms.

## Reproduction

```bash
/home/spark/.elan/bin/lean frontier-opt-r2-oss-e8-lattice-vector-quant/proofs.lean
python3 frontier-opt-r2-oss-e8-lattice-vector-quant/verify.py
python3 -m pytest frontier-opt-r2-oss-e8-lattice-vector-quant/test_e8_lattice_quant.py -v
```
