# Graveyard — `[NOT PROMISING]` 2-Bit Quantization Baselines & Pitfalls

## 1. `[NOT PROMISING]` Per-Tensor 2-Bit Uniform Min-Max Scalar Quantization
- **Failure Mode:** Setting quantization range `[w_min, w_max]` directly on heavy-tailed LLM weights allocates almost all 4 quantization levels to empty space between the bulk and extreme outliers, collapsing the bulk to 1–2 levels.
- **Breaks At:** Even `0.5%` $15\times\sigma$ outliers drive 2-bit SQNR down to **-19.614 dB** (MSE `207.52` vs `0.22` for `RHT + E8`), and even on pure $\mathcal{N}(0, 1)$ Gaussian weights (`256x256`) max-order statistics degrade SQNR to **0.365 dB**.
- **Replacement:** Two-sided Randomized Hadamard Transform (`W' = H_L D_L W D_R H_R`) + E8 lattice VQ.

## 2. `[NOT PROMISING]` Raw 2-Bit E8 Lattice Quantization Without Hadamard Incoherence
- **Failure Mode:** Applying E8 vector quantization directly to raw outlier-heavy weight matrices still suffers severe radial clipping when a single outlier entry forces an entire 8-vector far outside the $\|q\|_2^2 \le 10$ spherical codebook ball.
- **Breaks At:** Outlier incoherence $\mu(W) > 15$ (in our benchmark $\mu(W) = 32.48$): raw E8 SQNR collapses to **3.752 dB** (MSE `0.956`), losing **6.347 dB** compared to `RHT + E8` (**10.099 dB**).
- **Replacement:** Always pair E8 lattice quantization with two-sided Hadamard incoherence preprocessing (`Cornell-RelaxML/quip-sharp`).

## 3. `[NOT PROMISING]` Scalar 2-Bit Lloyd-Max Even After Hadamard Incoherence
- **Failure Mode:** Even after RHT renders weights nearly i.i.d. Gaussian ($\mu(W'): 32.48 \to 4.38$), independent 1D scalar quantization (`Z^1` product grid) cannot exploit 8D sphere-packing geometry ($16\times$ lower packing density than $E_8$) and hits the 1D scalar Gaussian rate-distortion floor of `9.30 dB` (`MSE = 0.1175`).
- **Breaks At:** Sub-3-bit regimes (`<= 2.0 bpw`), where `RHT + Scalar Lloyd-Max` stalls at **9.294 dB** vs **10.099 dB** for `RHT + E8` (**+0.805 dB** lattice shaping/packing gain, `16.9%` lower MSE).
- **Replacement:** 8-dimensional E8 lattice vector quantization (Conway-Sloane $O(1)$ decoder or QuIP# E8P / `llama.cpp` `IQ2_XXS` lookup tables).

## 4. `[NOT PROMISING]` Brute-Force 65,536-Entry Codebook Search Without E8 Parity Structure
- **Failure Mode:** Naively computing dot products against all $2^{16} = 65,536$ codewords per 8-vector costs $O(65536 \cdot 8)$ ops/vector and blows L1/L2 cache during quantization or dequantization.
- **Breaks At:** Large LLM linear layers (`>= 4096 x 4096`).
- **Replacement:** Conway-Sloane $O(1)$ nearest-point E8 decoding (exact in ~20 scalar ops/vector) or the QuIP# / `llama.cpp` `IQ2_XXS` factored representation (`256` unsigned base grid entries + `128` 7-bit even-parity sign masks).
