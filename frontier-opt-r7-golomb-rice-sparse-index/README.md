# Golomb-Rice & Elias-Gamma Optimal Gap Coding for Sparse CSR/BSR Indices

Pure information-theoretic algorithmic optimization slashing CSR/BSR sparse-weight and sparse-attention column index overhead by **3.96×–16.01×** vs. raw INT32 (and **49.8%–62.5%** total BF16-CSR HBM bandwidth) with 100% bit-exact streaming decoding.

## Core Algorithmic Structure

For sorted CSR/BSR column indices $0 \le c_0 < c_1 < \dots < c_{m-1}$:
1. **Lossless Gap Transform:** $d_0 = c_0$, $d_i = c_i - c_{i-1} - 1 \ge 0$. Under Bernoulli density $p = 1 - s$, $d_i \sim \text{Geometric}(p)$ with mean $\mu = s / (1 - s)$.
2. **Optimal Golomb-Rice ($M = 2^k$):** Choose $k^* = \max\big(0, \lfloor \log_2(\ln(2) \cdot \mu) \rfloor\big)$. Encode each gap $n$ as:
   - Unary quotient $q = \lfloor n / 2^k \rfloor$ ($q$ ones + terminating `0`, prefix-free).
   - Fixed $k$-bit LSB binary remainder $r = n \bmod 2^k$.
   - Exact bit length: $L_{\text{GR}}(k, n) = \lfloor n / 2^k \rfloor + 1 + k$.

## Lean 4 Formal Theorem Inventory (`proofs.lean`)

Verified with `/home/spark/.elan/bin/lean proofs.lean` (Lean 4.37.1, pure `Init` only — zero `Mathlib`, zero `sorry`, zero custom `axiom`s):

1. `golomb_rice_qr_bijection`: Exact quotient-remainder identity $(n / 2^k) \cdot 2^k + n \bmod 2^k = n$ with $n \bmod 2^k < 2^k$.
2. `golomb_rice_qr_unique`: Uniqueness of $(q, r)$ representation for $M = 2^k$.
3. `unary_encode_decode_roundtrip`: Exact streaming unary quotient round-trip `unaryDecode (unaryEncode q ++ rest) = some (q, rest)`.
4. `unary_prefix_free`: Prefix-free decodability of unary quotient codes.
5. `fixed_bits_roundtrip`: Exact streaming $k$-bit remainder round-trip for $r < 2^k$.
6. `golomb_rice_bitstream_roundtrip`: Full bit-exact streaming `decodeGR k (encodeGR k n ++ rest) = some (n, rest)`.
7. `golomb_rice_exact_bit_length`: `(encodeGR k n).length = (n / 2^k) + 1 + k`.
8. `golomb_rice_strict_int32_bound`: Strict dominance `(n / 2^k) + 1 + k < 32` for $k < 31, n < (31 - k) 2^k$.
9. `golomb_rice_int32_compression_4x`: $\ge 4\times$ compression ($\le 8$ bits/index) when $k \le 7, n < (8 - k) 2^k$.
10. `gap_encode_decode_roundtrip`: Exact lossless bijection of the gap transform on strictly increasing index lists.
11. `golomb_rice_k0_is_unary`: Pure-unary specialization at $k = 0$ (`grBitLen 0 n = n + 1`).
12. `golomb_rice_monotone_in_gap`: Bit length is monotone non-decreasing in gap size $n$.

## Verified Metrics (`sim.py`, `verify.py`, 64×4096 CSR Matrices)

| Sparsity | Mean Gap | $k^*$ | Shannon Entropy | Golomb-Rice (b/nnz) | Elias-Gamma (b/nnz) | GR vs INT32 | BF16 CSR HBM Cut | Lossless |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `50%` | `0.998` | `0` | `2.000` | `1.998` | `2.264` | `16.013x` | `62.50%` | 100% |
| `75%` | `3.000` | `1` | `3.245` | `3.286` | `3.641` | `9.738x` | `59.82%` | 100% |
| `85%` | `5.660` | `1` | `4.066` | `4.601` | `4.758` | `6.956x` | `57.08%` | 100% |
| `90%` | `8.903` | `2` | `4.690` | `4.881` | `5.691` | `6.556x` | `56.50%` | 100% |
| `95%` | `19.133` | `3` | `5.728` | `5.990` | `7.424` | `5.343x` | `54.19%` | 100% |
| `98%` | `48.471` | `5` | `7.072` | `7.081` | `9.859` | `4.519x` | `51.92%` | 100% |
| `99%` | `96.658` | `6` | `8.079` | `8.075` | `11.721` | `3.963x` | `49.84%` | 100% |

## Reproduction

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
