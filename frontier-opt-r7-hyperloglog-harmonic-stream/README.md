# Flajolet HyperLogLog (HLL) & HLL++ Harmonic-Mean Streaming Cardinality

Fundamental streaming algorithm replacing $O(N)$ exact hash sets with $O(m \log \log N)$ **6-bit register sketches** (**`1.5 KB`** for $p = 11, m = 2048$):

- **Harmonic-Mean Estimator**: $E = \alpha_m m^2 \left(\sum_{j=0}^{m-1} 2^{-M[j]}\right)^{-1}$ suppresses right-tail hash-collision outliers, achieving Flajolet's theoretical Relative Standard Error $\approx 1.04 / \sqrt{m}$.
- **HLL++ Small-Range LinearCounting**: Switches to $m \ln(m / V)$ when $E \le 2.5 m$ and $V > 0$, eliminating $>100\%$ small-cardinality bias.
- **Exact Distributed Mergeability**: Register-wise `max` forms a commutative, associative, idempotent monoid with identity `0`, allowing arbitrary distributed reduction without double-counting.

---

## Verified Benchmark Metrics

### 1. Precision vs. Relative Standard Error ($N = 50{,}000$, 50 Independent Trials)

| $p$ | Registers $m$ | Memory (6-bit) | Theory $1.04/\sqrt{m}$ | **HLL Harmonic RSE** | Geometric LogLog RSE | Arithmetic LogLog RSE |
|---:|---:|---:|---:|---:|---:|---:|
| `8` | `256` | `192 B` | `6.50%` | **`6.59%`** | `8.90%` | `9,939.4%` |
| `10` | `1,024` | `768 B` | `3.25%` | **`3.05%`** | `4.17%` | `2,919.4%` |
| `11` | `2,048` | **`1.5 KB`** | `2.30%` | **`2.36%`** | `3.10%` | `1,694.3%` |
| `12` | `4,096` | `3.0 KB` | `1.62%` | **`1.76%`** | `2.20%` | `1,088.5%` |

### 2. Cardinality Sweep & Memory Collapse ($p = 11$, $m = 2048$, `1.5 KB`)

| True Cardinality $N$ | Raw HLL Error | **HLL++ Error** | Packed 64-Bit Set | Memory Collapse |
|---:|---:|---:|---:|---:|
| `100` | `1,423.1%` | **`3.77%`** | `800 B` | `0.5x` |
| `1,000` | `100.6%` | **`1.01%`** | `8.0 KB` | `5.2x` |
| `10,000` | `0.59%` | **`0.59%`** | `80.0 KB` | `52.1x` |
| `100,000` | `1.67%` | **`1.67%`** | `800.0 KB` | `520.8x` |
| `500,000` | `1.06%` | **`1.06%`** | `4.0 MB` | **`2,604.2x`** |
| `1,000,000,000` | `~2.30%` (theory) | **`~2.30%`** | `8.0 GB` | **`5,208,333x`** |

### 3. Distributed 8-Shard Mergeability (`20K` Shared Duplicates + `10K` Unique/Shard)

- Exact union cardinality: `100,000`
- Merged HLL++ estimate: **`99,898.7`** (**`0.10%` error**), **`0`** register diff vs. single-stream union, **`0`** register diff forward vs. reverse merge order.
- Naive sum of shard estimates: `242,049.8` (`+142.0%` double-counting error).

---

## Lean 4 Formal Theorem Inventory (`proofs.lean`)

12 machine-checked theorems in pure Lean 4 core (`Init` only — zero `Mathlib`, zero `sorry`, zero custom `axiom`s):

1. `reg_max_comm`: `max x y = max y x`.
2. `reg_max_assoc`: `max (max x y) z = max x (max y z)`.
3. `reg_max_idem`: `max x x = x`.
4. `reg_max_zero`: `max 0 x = x ∧ max x 0 = x`.
5. `hllMerge_comm`: `hllMerge a b = hllMerge b a`.
6. `hllMerge_assoc`: `hllMerge (hllMerge a b) c = hllMerge a (hllMerge b c)`.
7. `hllMerge_idem`: `hllMerge a a = a` (zero double-counting).
8. `hllMerge_zero_left`: `hllMerge (hllZero a.length) a = a`.
9. `hm_le_am_two`: `4*a*b <= (a+b)^2` (strict whenever `a ≠ b`), exact cleared-denominator 2-term `HM <= AM`.
10. `hm_le_am_three`: `9*a*b*c <= (a+b+c)*(ab+bc+ca)` for `a, b, c >= 0`, exact 3-term `HM <= AM`.
11. `hll_memory_dominance`: `m * 6 < N * 64` whenever `0 < N` and `m <= 10*N`.
12. `hll_compression_factor_bound`: `k * (m * 6) <= N * 64` whenever `3 * k * m <= 32 * N`.

---

## Reproduction Commands

```bash
# 1. Verify all 12 pure Lean 4 proofs
/home/spark/.elan/bin/lean proofs.lean

# 2. Run benchmark simulator
python3 sim.py

# 3. Run full 7-check verification suite
python3 verify.py

# 4. Run pytest test suite
python3 -m pytest -q
```

See `graveyard.md` for quantitative failure analyses of 4 rejected naive designs.
