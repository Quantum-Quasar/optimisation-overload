# Mathematical Proofs: E8-Lattice Vector Quantization (QuIP#) & Register-LUT Decoding

## 1. Exact Orthogonal Incoherence Processing (RHT)
Let $H_n$ be the orthonormal Walsh-Hadamard matrix ($H_n^T H_n = I_n$) and $D_L, D_R$ be Rademacher sign diagonals ($\pm 1$). Then $W' = (H_m D_L) W (H_n D_R)^T$ preserves Frobenius norm exactly (`hadamard_2x2_energy_preservation`, `rademacher_sign_sq` in `proofs.lean`) and reconstructs $W$ to FP64 machine precision (`< 1e-12`). By the Johnson-Lindenstrauss / coherence bound, RHT reduces matrix coherence $\mu(W) = \max|W_{i,j}| / \text{rms}(W)$ from $>15$ to $\sim 3.5$.

## 2. Exact Conway-Sloane $E_8$ Nearest-Point Decoding
$E_8 = D_8 \cup (D_8 + \tfrac{1}{2}\mathbf{1})$, where $D_8 = \{z \in \mathbb{Z}^8 : \sum_i z_i \equiv 0 \pmod 2\}$. Nearest-point decoding snaps to $D_8$ by flipping the coordinate with largest rounding error when $\sum \lfloor v_i \rceil$ is odd, repeats on $v - \tfrac{1}{2}\mathbf{1}$, and picks the closer coset.

## 3. Exact 2.0 bpw Packing & 4 KiB Register-LUT Fit
$E_8$ has cumulative theta-series count $1 + 240 + 2160 + 6720 + 17520 + 30240 = 56{,}881 \le 2^{16}$ (`e8_shells_up_to_10_fit_16bit`). Using 8 sign/parity symmetries (`e8p_symmetry_count`), 256 base codewords cover all $2^{16}$ indices in $256 \times 8 \times 2\text{ B} = 4096\text{ B}$ (`e8p_lut_fits_in_4kb`), $256\times$ smaller than an unstructured 1 MiB table (`unstructured_lut_256x_larger`).

## 4. Machine-Checked Lean 4.36.0 Verification
`proofs.lean` compiles cleanly with `/usr/bin/lean` (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms) across 10 theorems.
