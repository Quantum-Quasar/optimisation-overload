# Graveyard: Rejected & Failed Low-Rank SVD Designs

All failure modes below are deterministically verified by `sim.py` and `verify.py` on `1024 × 1024` matrices (`k = 32, p = 8`).

---

## 1. `Full-Dense-SVD` (`np.linalg.svd` on Full `m × n` Weights)
- **Design:** Compute the exact full $O(m n \min(m, n))$ SVD and truncate to top-`k` singular triplets.
- **Failure Mode:** Cubic $O(m n \min(m, n))$ wall-clock blowup — especially severe on heavy-tailed spectra where LAPACK's divide-and-conquer bidiagonal SVD performs extensive deflation iterations.
- **Quantitative Breakdown (`sim.py`):**
  - `LoRA-ExactRank32`: `1,397.83 ms` (**`14.3×` slower** than `Gaussian-rSVD q=0` at identical `~2.9e-15` machine precision).
  - `KV-PowerLaw-1.2`: `917.50 ms` (**`14.1×–31.4×` slower** than rSVD).
  - `MoE-SlowDecay-0.6`: `7,656.81 ms` (**`10.8×–34.7×` slower** than rSVD / SRHT-rSVD).

## 2. `Zero-Power-rSVD` (`q = 0` on Power-Law & Heavy-Tail Spectra)
- **Design:** Single-pass randomized range finder `Y = A Omega` with zero subspace power iterations (`q = 0`).
- **Failure Mode:** Without power-iteration singular-gap amplification (`power_iteration_gap_amplification` in `proofs.lean`), the `n - k` tail singular values leak into the sketch subspace `col(Q)`.
- **Quantitative Breakdown (`sim.py`):**
  - `KV-PowerLaw-1.2`: Relative Frobenius error inflates by **`+51.6%` (`1.5165×` OPT)** for Gaussian and **`+46.6%` (`1.4656×` OPT)** for SRHT — vs **`1.0021×–1.0025×` OPT** with `q = 2`!
  - `MoE-SlowDecay-0.6`: Error inflates by **`+24.4%` (`1.2439×` OPT)** for Gaussian and **`+22.6%` (`1.2262×` OPT)** for SRHT — vs **`1.0034×–1.0039×` OPT** with `q = 2`!

## 3. `Unorthogonalized-Power-Iteration` (`Y = (A A^T)^q A Omega` Without Intermediate QR)
- **Design:** Compute `(A A^T)^q Y` directly before calling QR once at the end.
- **Failure Mode:** Floating-point dynamic range collapse! Squaring the condition number `2q + 1` times wipes out singular components below $\epsilon_{\text{mach}}^{1/(2q+1)} \cdot \sigma_1$ (at `q = 2`, anything below $10^{-3.2} \sigma_1$ vanishes into rounding noise).
- **Fix:** Halko-Martinsson-Tropp Algorithm 4.4 (`_power_iterate_qr` in `sim.py`) applies reduced QR orthogonalization at every half-step (`A.T @ Q` and `A @ Z`), preserving full 64-bit dynamic range.

## 4. `Unpadded-Direct-Dense-Hadamard` (Materializing Full `n × n` Hadamard Matrix)
- **Design:** Explicitly form the dense `n × n` Hadamard matrix `H_n` and compute `A @ H_n`.
- **Failure Mode:** Destroys the $O(m n \log n)$ complexity advantage of SRHT, reverting to $O(m n^2)$ compute and $O(n^2)$ memory!
- **Fix:** In-place vectorized butterfly `fwht_rows` in `sim.py` executes $\log_2(n)$ butterfly stages in $O(m n \log n)$ FLOPs and $O(m n)$ memory without ever materializing `H_n`.
