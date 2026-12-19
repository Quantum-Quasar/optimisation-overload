# Knuth–Yao Quadrangle Inequality Speedup (`O(N^3) -> O(N^2)`)

Fundamental algorithmic optimization eliminating redundant inner split-point searches in interval dynamic programming (Optimal Binary Search Trees, Optimal File/Chunk Merging, and Convex Quadratic Sequence Segmentation) with **bit-exact identical optimal cost (`diff == 0`)**.

## Core Algorithmic Principle

For interval DP recurrences of the form:
$$\mathrm{dp}[i][j] = \min_{i < k < j} \bigl(\mathrm{dp}[i][k] + \mathrm{dp}[k][j]\bigr) + w(i, j)$$
whenever the interval cost $w(i, j)$ satisfies:
1. **Quadrangle Inequality (QI):** $w(a, c) + w(b, d) \le w(a, d) + w(b, c)$ for all $a \le b \le c \le d$, and
2. **Monotonicity on the lattice of intervals:** $w(b, c) \le w(a, d)$ for $[b, c] \subseteq [a, d]$,

Yao's Theorem (1980) / Knuth's Theorem (1971) guarantees that the optimal split table is monotone:
$$\mathrm{opt}[i][j - 1] \le \mathrm{opt}[i][j] \le \mathrm{opt}[i + 1][j].$$

Restricting the inner loop to $k \in [\mathrm{opt}[i][j - 1], \mathrm{opt}[i + 1][j]]$ causes the search widths along every diagonal $\ell = j - i$ to **telescope**:
$$\sum_{i=0}^{N - \ell} \bigl(\mathrm{opt}[i + 1][i + \ell] - \mathrm{opt}[i][i + \ell - 1] + 1\bigr) \le 2N,$$
collapsing total work across all $N$ diagonals from $\Theta(N^3)$ to $\le 2N^2 = O(N^2)$.

## Formal Verification (`proofs.lean`)

Pure Lean 4 (`Init` only — zero `Mathlib`, zero `sorry`, zero custom `axiom`), **14 formally verified theorems**:
- `telescoping_sum_exact` & `telescoping_diagonal_linear_bound`: Exact telescoping sum identity and $\le 2N$ linear work per diagonal.
- `knuth_yao_total_work_quadratic`, `knuth_yao_strictly_beats_cubic`, `knuth_yao_n400_strict_33x_collapse`: Proves $2N^2 < N^3 / 6$ for all $N \ge 13$ and $> 33\times$ guaranteed collapse at $N = 400$.
- `prefix_sum_quadrangle_exact_equality` & `prefix_sum_monotone_containment`: Exact QI equality and containment monotonicity for non-negative prefix-sum weights $w(i, j) = P[j] - P[i]$.
- `convex_quadratic_gap_exact` & `convex_quadratic_quadrangle_inequality`: Proves the exact algebraic QI gap $2(b - a)(d - c) \ge 0$ for convex quadratic costs $w(i, j) = (P[j] - P[i])^2$.
- `quadrangle_implies_right_split_monotonicity` & `quadrangle_implies_left_split_monotonicity`: Core Knuth–Yao exchange lemmas proving $\mathrm{opt}[i][j-1] \le \mathrm{opt}[i][j] \le \mathrm{opt}[i+1][j]$.
- `matrix_chain_violates_quadrangle`: Concrete proof that Matrix Chain Multiplication violates QI ($101 > 20$).

Verify with:
```bash
/home/spark/.elan/bin/lean proofs.lean
```

## Deterministic Benchmark Results (`sim.py`)

| Problem | $N$ | Naive Comps | Knuth–Yao Comps | Comp Reduction | Wall-Clock Speedup | Cost Diff | Monotonicity |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Optimal BST** | 100 | 171,600 | 9,805 | 17.50x | 7.98x | 0 | 100.0% |
| **Optimal BST** | 200 | 1,353,200 | 40,743 | 33.21x | 13.57x | 0 | 100.0% |
| **Optimal BST** | 400 | 10,746,400 | 160,150 | **67.10x** | **36.47x** | **0** | **100.0%** |
| **Optimal Chunk-Merge** | 100 | 166,551 | 9,562 | 17.42x | 6.15x | 0 | 100.0% |
| **Optimal Chunk-Merge** | 200 | 1,333,101 | 40,307 | 33.07x | 11.00x | 0 | 100.0% |
| **Optimal Chunk-Merge** | 400 | 10,666,201 | 160,037 | **66.65x** | **31.20x** | **0** | **100.0%** |
| **Convex Quadratic Seg** | 100 | 166,551 | 9,517 | 17.50x | 5.89x | 0 | 100.0% |
| **Convex Quadratic Seg** | 200 | 1,333,101 | 40,327 | 33.06x | 12.44x | 0 | 100.0% |
| **Convex Quadratic Seg** | 400 | 10,666,201 | 159,806 | **66.74x** | **44.31x** | **0** | **100.0%** |

- **Exhaustive Quadrangle Inequality check ($N = 50$):** 100.0% across all 316,251 4-tuples $(a \le b \le c \le d)$ on all three problems.
- **MCM Counterexample (`dims = [42, 32, 26, 14, 16, 3, 4]`):** Naive exact cost = `8,796` vs blind Knuth–Yao = `33,404` (`+24,608` error, 3.80x worse), demonstrating why the Quadrangle Inequality is mandatory.

## Usage & Verification

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
