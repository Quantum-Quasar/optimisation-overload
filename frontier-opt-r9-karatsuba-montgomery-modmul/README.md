# Montgomery Modular Multiplication (REDC) & Division-Free NTT Polynomial Kernels

Eliminates expensive hardware integer division (`% q`) inside Number Theoretic Transforms (NTT) for FHE and zkML polynomial convolutions by operating in Montgomery form $\bar{a} = a R \bmod q$ ($R = 2^{32}$), replacing every division with a bit-mask, 2 integer multiplications, a bit-shift `>> 32`, and at most 1 conditional subtraction.

## Core Montgomery REDC & Harvey NTT Algebra

For any odd modulus $q < 2^{31}$ and radix $R = 2^{32}$, precompute $q' = -q^{-1} \bmod R$ so $q \cdot q' \equiv -1 \pmod R$. Given any $0 \le T < R \cdot q$:
1. $m = (T \cdot q') \mathbin{\&} (2^{32} - 1)$
2. $t = (T + m \cdot q) \gg 32$ — exact division by $R$ (since $R \mid T + m q$) with $0 \le t < 2q$
3. Canonical reduction: `t - q if t >= q else t` (at most 1 conditional subtraction, **0 divisions**)

In **Harvey lazy-reduction radix-2 Cooley-Tukey NTT**, intermediates stay in $[0, 2q)$ across butterfly stages (`u + v` and `u + 2q - v` stay in $[0, 4q)$), reducing to $[0, q)$ only once at the end of the transform.

## Lean 4 Formal Theorem Inventory (`proofs.lean`)

Verified with `/home/spark/.elan/bin/lean proofs.lean` (Lean 4.37.1, pure `Init` only — zero `Mathlib`, zero `sorry`, zero custom `axiom`s):

1. `redc_exact_divisibility`: $R \mid (T + m \cdot N)$ when $(N \cdot N' + 1) \bmod R = 0$.
2. `redcRaw_times_R`: `redcRaw * R = T + m * N`.
3. `redcRaw_congruence`: `(redcRaw * R) % N = T % N`.
4. `redc_range_bound`: For $T < R \cdot N$, `redcRaw < 2 * N`.
5. `redc_canonical_bound`: For $T < R \cdot N$, `redc < N` (at most 1 conditional subtraction).
6. `redc_mod_eq_redcRaw_mod`: Conditional subtraction preserves congruence mod $N$.
7. `redc_congruence`: `(redc * R) % N = T % N` for $T < R \cdot N$.
8. `mont_mul_congruence`: `(montMul x y * R) % N = (x * y) % N`.
9. `mont_mul_homomorphism`: `toMont(a) *_M toMont(b) = toMont(a * b)`.
10. `fromMont_toMont_roundtrip`: `fromMont(toMont(a)) = a % N`.
11. `mont_add_homomorphism`: `montAdd (toMont a) (toMont b) = toMont (a + b)`.
12. `harvey_lazy_butterfly_bound`: Harvey butterfly stays strictly `< 4 * N` with 0 divisions.
13. `montgomery_zero_divisions_vs_naive`: `0` divisions vs. `(N/2) * log2(N)` in naive `% q` NTT.
14. `ntt_complexity_dominance`: Strict $O(N \log N)$ vs. $O(N^2)$ schoolbook dominance.

## Verified Benchmarks (`sim.py`, `verify.py`)

| Prime $q$ | NTT Size $N$ | Mont Inner Divs | Naive NTT Divs | Mismatches (vs NTT / Schoolbook) | Wall Speedup vs Naive NTT / Schoolbook | HW Cycle Speedup vs Naive NTT / Schoolbook |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `998244353` | `1024` | `0` | `17,408` | `0 / 0` | `0.552x / 1.38x` | `3.636x / 59.0x` |
| `998244353` | `4096` | `0` | `81,920` | `0 / 0` | `0.565x / 3.55x` | `3.636x / 196.5x` |
| `998244353` | `16384` | `0` | `376,832` | `0 / —` | **`1.626x`** / — | **`3.636x / 673.8x`** |
| `12289` | `1024` | `0` | `17,408` | `0 / 0` | `0.606x / 0.66x` | `3.636x / 59.0x` |
| `12289` | `4096` | `0` | `81,920` | `0 / 0` | `0.807x / 5.12x` | `3.636x / 196.5x` |

## Reproduction

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
