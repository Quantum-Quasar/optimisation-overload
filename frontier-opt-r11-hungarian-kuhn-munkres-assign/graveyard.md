# Graveyard: Failed & Suboptimal Approaches to Bipartite Assignment

## 1. Naive Greedy Matching (Arbitrarily Bad Local Minima)
- **Attempt:** Sort all $N^2$ edges `(i, j)` by ascending cost $c_{ij}$ and greedily accept every edge whose endpoints are unmatched (`assign_greedy`).
- **Why it fails:** Accepting a slightly cheaper edge $(0, 0)$ can lock out the only low-cost option for another row, forcing an arbitrarily expensive fallback edge $(1, 1)$ of cost $M \to \infty$.
- **Adversarial counterexample (`sim.py`):**
  $$C = \begin{pmatrix} 1 & 2 \\ 2 & 1000 \end{pmatrix}$$
  - Greedy picks $(0, 0)$ (cost `1`), forcing $(1, 1)$ (cost `1000`) $\implies$ total cost **`1001.0`**.
  - Kuhn-Munkres picks $(0, 1), (1, 0)$ $\implies$ total cost **`4.0`** (Greedy is **`250.2x`** worse, and unboundedly worse as $M \to \infty$).
- **Realistic MoE Expert-to-GPU placement impact (`sim.py`):**
  - `N = 8`: Greedy is `+1.27%` suboptimal (`166.020` vs `163.938`).
  - `N = 32`: Greedy is **`+15.51%`** suboptimal (`5167.110` vs `4473.303`).
  - `N = 128`: Greedy is **`+4.58%`** suboptimal (`78382.726` vs `74949.179`).
  - `N = 256`: Greedy is `+1.51%` suboptimal (`312188.743` vs `307550.152`).

## 2. Brute-Force $O(N!)$ Permutation Search (Factorial Blowup)
- **Attempt:** Enumerate all $N!$ bijections (`assign_bruteforce`) to guarantee exact global optimality.
- **Why it fails:** $N!$ overtakes $N^3$ at $N = 6$ (formally proved in `cubic_beats_factorial` in `proofs.lean`: $n^3 < n!$ for all $n \ge 6$).
  - At `N = 8` ($8! = 40,320$ permutations): Brute-Force already takes **`34.18 ms`** vs. **`0.43 ms`** for `O(N^3)` Hungarian (**`79.5x` slower**).
  - At `N = 32`: $32! \approx 2.63 \times 10^{35}$ (intractable for the lifetime of the universe), whereas `O(N^3)` Hungarian solves it in **`1.84 ms`** with an exact LP dual certificate.

## 3. Naive $O(N^4)$ Kuhn-Munkres Without `minv` Slack-Array Caching
- **Attempt:** Textbook BFS/DFS Kuhn-Munkres (`hungarian_naive_n4`) that rescans the entire $S \times (V \setminus T)$ submatrix in $O(N^2)$ to compute $\delta = \min_{i \in S, j \notin T} (c_{ij} - u_i - v_j)$ on every dual update step.
- **Why it is suboptimal:** Each of the $N$ row augmentations can trigger up to $N$ dual updates; paying $O(N^2)$ per update inflates total runtime to **$O(N^4)$**.
- **Resolution (`minv` slack caching):** Maintain `minv[j] = min_{i in S} (c_{ij} - u_i - v_j)` in an $O(N)$ array updated incrementally only when a new row `i0` enters `S`, collapsing each dual update from $O(N^2)$ to $O(N)$ and total runtime from $O(N^4)$ to **$O(N^3)$**.
- **Measured impact in `sim.py` (`N = 64` MoE placement):**
  - Naive `O(N^4)` Hungarian (`hungarian_naive_n4`): **`54.94 ms`**
  - `O(N^3)` `minv`-cached Hungarian (`hungarian_assign`): **`5.47 ms`** (**`10.04x` speedup** at just `N = 64`, `0.0e+00` cost diff — and growing linearly with $N$).
