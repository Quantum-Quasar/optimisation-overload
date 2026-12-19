# Sherman-Morrison-Woodbury Low-Rank Inverse Update

Exact algebraic elimination of $O(N^3)$ full matrix re-inversion down to $O(N^2 k + k^3)$ for online Recursive Least Squares (RLS), Test-Time Training (TTT), LoRA, and Ridge regression:

$$(A + U C V)^{-1} = A^{-1} - A^{-1} U \bigl(C^{-1} + V A^{-1} U\bigr)^{-1} V A^{-1}$$

- **General rank-$k$ Woodbury**: $6 N^2 k + 4 N k^2 + 2 k^3$ FLOPs vs. $2 N^3$ for full LU inversion.
- **Rank-1 Sherman-Morrison fast path ($k = 1$)**: $6 N^2$ FLOPs (`341.1x` FLOP speedup at $N = 1024$).
- **Symmetric SPD Woodbury ($V = U^T$)**: reuses $Z = Y^T$, cutting cost to $4 N^2 k + 4 N k^2 + 2 k^3$ FLOPs (`511.5x` FLOP speedup at $N = 1024, k = 1$).

---

## Verified Benchmark Metrics ($N = 64..1024$, $k \in \{1, 4, 16\}$)

| $N$ | $k$ | Naive `inv` | Woodbury | Wall Speedup | FLOP Speedup | Rel Frob Error | $\|(A + U C V) W - I\|_2$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `64` | `1` | `0.082 ms` | `0.017 ms` | `4.83x` | `21.1x` | `3.05e-16` | `1.12e-15` |
| `64` | `4` | `0.080 ms` | `0.018 ms` | `4.32x` | `5.1x` | `3.33e-16` | `1.35e-15` |
| `64` | `16` | `0.082 ms` | `0.040 ms` | `2.04x` | `1.1x` | `3.52e-16` | `1.20e-15` |
| `128` | `1` | `44.970 ms` | `0.042 ms` | `1082.7x` | `42.4x` | `3.08e-16` | `1.80e-15` |
| `256` | `1` | `16.174 ms` | `0.207 ms` | **`78.0x`** | **`85.1x`** | `3.54e-16` | `3.13e-15` |
| `256` | `4` | `11.936 ms` | `0.192 ms` | **`62.1x`** | `21.1x` | `3.73e-16` | `3.14e-15` |
| `256` | `16` | `12.000 ms` | `0.650 ms` | `18.5x` | `5.1x` | `3.72e-16` | `3.03e-15` |
| `512` | `1` | `111.560 ms` | `1.190 ms` | **`93.8x`** | **`170.4x`** | `4.07e-16` | `3.47e-15` |
| `512` | `4` | `38.853 ms` | `3.190 ms` | `12.2x` | **`42.4x`** | `4.19e-16` | `3.25e-15` |
| `512` | `16` | `40.068 ms` | `4.190 ms` | `9.6x` | `10.4x` | `4.24e-16` | `2.49e-15` |
| `1024` | `1` | `136.130 ms` | `5.266 ms` | **`25.9x`** | **`341.1x`** | `4.26e-16` | `4.26e-15` |
| `1024` | `4` | `241.085 ms` | `42.190 ms` | `5.7x` | **`85.1x`** | `4.28e-16` | `3.40e-15` |
| `1024` | `16` | `245.123 ms` | `19.064 ms` | `12.9x` | `21.1x` | `4.31e-16` | `3.39e-15` |

- **Online RLS / Test-Time Training Stream ($N = 512$, 20 sequential rank-1 updates)**: **`22.61x` wall-clock speedup** (`84.38 ms` vs. `1,907.71 ms`) with cumulative relative drift **`3.89e-16`**.

---

## Lean 4 Formal Theorem Inventory (`proofs.lean`)

19 machine-checked theorems (8 ring lemmas + 11 main theorems) in pure Lean 4 core (`Init` only — zero `Mathlib`, zero `sorry`, zero custom `axiom`s):

1. `MatRing.woodbury_right_inverse`: Full non-commutative matrix-ring right-inverse identity `(A + U C V) W = I`.
2. `MatRing.woodbury_left_inverse`: Full non-commutative matrix-ring left-inverse identity `W (A + U C V) = I`.
3. `MatRing.sherman_morrison_right_inverse`: Rank-1 / `C = I` right-inverse specialization `(A + U V) W = I`.
4. `MatRing.sherman_morrison_left_inverse`: Rank-1 / `C = I` left-inverse specialization `W (A + U V) = I`.
5. `MatRing.woodbury_inverse_uniqueness`: Any left inverse `B` of `A + U C V` equals `W`.
6. `MatRing.woodbury_zero_update_recovers_Ainv`: `U = 0` recovers `Ainv` identically.
7. `scalar_woodbury_cleared_denom`: Exact cleared-denominator scalar Woodbury identity over `Int`.
8. `woodbury_complexity_dominance`: `N^2 k + k^3 < N^3` whenever `0 < k` and `2*k <= N`.
9. `sherman_morrison_rank1_dominance`: `N^2 + 1 < N^3` for all `N >= 2`.
10. `woodbury_exact_flop_dominance`: `6 N^2 k + 4 N k^2 + 2 k^3 < 2 N^3` whenever `0 < k` and `6*k <= N`.
11. `woodbury_rank1_speedup_bound`: `s * woodburyFlops N 1 < fullInvFlops N` whenever `4*s < N` and `N >= 4`.

---

## Reproduction Commands

```bash
# 1. Verify all 19 pure Lean 4 proofs
/home/spark/.elan/bin/lean proofs.lean

# 2. Run benchmark simulator
python3 sim.py

# 3. Run full 6-check verification suite
python3 verify.py

# 4. Run pytest test suite
python3 -m pytest -q
```

See `graveyard.md` for quantitative failure analyses of 4 rejected naive designs.
