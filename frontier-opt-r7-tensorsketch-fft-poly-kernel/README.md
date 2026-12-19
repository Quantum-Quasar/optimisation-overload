# Pham-Pagh TensorSketch: FFT Circular-Convolution Polynomial Kernel Sketching

Pure algorithmic optimization eliminating $O(d^p)$ outer-product materialization for degree-$p$ polynomial kernels. Using Pham & Pagh's FFT circular-convolution identity:
$$\operatorname{CS}(x \otimes y) = \operatorname{IFFT}\!\left(\operatorname{FFT}(\operatorname{CS}_1(x)) \odot \operatorname{FFT}(\operatorname{CS}_2(y))\right)$$
TensorSketch computes the **exact** CountSketch of $x^{\otimes p}$ in $O(p(d + D \log D))$ time and $O(p D)$ memory, achieving unbiased inner-product estimation $\mathbb{E}[\langle \operatorname{TS}(x), \operatorname{TS}(y) \rangle] = \langle x, y \rangle^p$ with $O(1/D)$ variance.

## Lean 4 Formal Theorem Inventory (`proofs.lean`)
Verified with pure Lean 4 core (`Init` only — **0 `Mathlib`, 0 `sorry`, 0 custom axioms**, **18 theorems** including 12 main results + 6 summation/sifting lemmas):
1. `sign_hash_multiplicative_closure` — $s_1, s_2 \in \{-1, +1\} \implies s_1 s_2 \in \{-1, +1\}$.
2. `sign_hash_square_eq_one` — $s \in \{-1, +1\} \implies s^2 = 1$.
3. `sign_hash_zero_mean_sum` — Balanced sign-hash cross-term cancellation.
4. `mod_add_compat` — $((h_1 \bmod D) + (h_2 \bmod D)) \bmod D = (h_1 + h_2) \bmod D$.
5. `circular_conv_index_sum_equiv` — **Central Pham-Pagh Theorem**: exact equality of circular convolution $\operatorname{CS}_1(x) *_D \operatorname{CS}_2(y)$ and explicit outer-product $\operatorname{CS}(x \otimes y)$ over `Int` for arbitrary $d_1, d_2, D > 0$.
6. `outer_product_inner_prod_factorization` — $\langle x \otimes y, u \otimes v \rangle = \langle x, u \rangle \langle y, v \rangle$.
7. `degree_2_kernel_power_factorization` — $\langle x \otimes x, u \otimes u \rangle = \langle x, u \rangle^2$.
8. `countsketch_linearity` — $\operatorname{CS}(x + y) = \operatorname{CS}(x) + \operatorname{CS}(y)$.
9. `circular_conv_comm` — $(a *_D b)_r = (b *_D a)_r$.
10. `tensorsketch_complexity_collapse_p2` — $D \log_2 D \ll d^2$ (`> 400×` asymptotic ratio at $d=2048, D=1024$).
11. `tensorsketch_complexity_collapse_p3` — Degree-3 $> 650\times$ complexity collapse at $d=512, D=1024$.
12. `memory_collapse_no_materialization` — Exact `2048×` memory collapse ($2D$ vs $d^2$ at $d=2048, D=1024$).

## Verified Metrics (`seed=2026`)

### 1. Exact Equivalence: Explicit $\operatorname{CS}(x \otimes y)$ vs. FFT TensorSketch
- Degree `p=2` (`d=256, D=512`): max abs error **`2.132e-14`** (`< 1e-12`)
- Degree `p=3` (`d=32, D=256`): max abs error **`1.776e-14`** (`< 1e-12`)

### 2. Unbiased Polynomial Kernel Estimation (`2,000` trials, `d=128, D=512`)
- `p=2`: Exact `9.8396` vs. Empirical Mean `9.8746 ± 0.0280` (`rel_bias = 0.36%`, `z = 1.25`)
- `p=3`: Exact `30.8651` vs. Empirical Mean `30.9564 ± 0.1412` (`rel_bias = 0.30%`, `z = 0.65`)
- **$O(1/D)$ Variance Decay (`p=2`):** `D=128 -> 6.594` | `D=512 -> 1.699` | `D=2048 -> 0.401`

### 3. Scaling Collapse (`p=2, D=1024`): Explicit $O(d^2)$ vs. FFT TensorSketch $O(d + D \log D)$
| $d$ | Explicit (ms) | FFT TS (ms) | Wall Speedup | FLOP Red. | Mem Red. |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 0.864 | 0.0270 | 32.0× | 2.5× | 32× |
| 512 | 7.595 | 0.0280 | 271.4× | 9.7× | 128× |
| 1024 | 26.372 | 0.0316 | 833.8× | 37.9× | 512× |
| **2048** | **147.306** | **0.0310** | **4,754.7×** | **144.6×** | **2,048×** |

- **Degree-3 Collapse (`d=512, D=1024`):** **`3,709.6×` FLOP reduction**, **`43,691×` memory reduction**.

## Reproduction
```bash
PYTHONDONTWRITEBYTECODE=1 python3 sim.py
PYTHONDONTWRITEBYTECODE=1 python3 verify.py
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -o cache_dir=/tmp/pytest_cache_ts
/home/spark/.elan/bin/lean proofs.lean
```
