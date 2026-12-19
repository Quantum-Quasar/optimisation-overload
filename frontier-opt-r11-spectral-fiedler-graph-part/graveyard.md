# Graveyard — Quantitative Failure Modes & Rejected Partitioning Approaches

### 1. Naive Contiguous / ID-Order Partitioning Cutting Through Dense Clusters
- **Hypothesis:** Partition distributed GNN or tensor-parallel graphs by splitting vertex IDs into contiguous ranges `[0..N/k-1], [N/k..2N/k-1], ...` to avoid preprocessing overhead.
- **Observed Failure:** When node IDs are unstructured or shuffled relative to topological locality (standard in real GNN datasets and unstructured meshes), contiguous cuts slice uniformly across dense intra-cluster edges. On `Mesh-1024 (k=2)`, contiguous ID partitioning cuts **967 edges** vs **44 edges** for Fiedler spectral bisection (**21.98× more inter-GPU AlltoAll traffic**); on `SBM-1024 (k=8)`, contiguous cuts **6,826 edges** vs **759 edges** (**8.99× worse**).
- **Exact `breaks_at`:** Any non-topological node ordering immediately degrades cut ratio to the random-graph expectation `(k - 1) / k * |E|`.

### 2. Dense `O(N^3)` Full Eigendecomposition (`np.linalg.eigh(L_dense)`)
- **Hypothesis:** Materialize the dense `N × N` Laplacian matrix and run full symmetric eigendecomposition to extract `v_2`.
- **Observed Failure:** Dense `eigh` requires `O(N^2)` memory and `O(N^3)` FLOPs (`> 10^9` FLOPs at `N = 1024`, `> 10^{12}` at `N = 10,000`), whereas we only need a single eigenpair `(lambda_2, v_2)`. Sparse Lanczos with nullspace deflation computes `(lambda_2, v_2)` in `O(m |E|)` (`m ≈ 80` sparse matvecs) — strictly dominating dense `O(N^3)` whenever `m * d < N^2` (proven in `proofs.lean::sparse_lanczos_beats_dense_eig`).
- **Exact `breaks_at`:** `N >= 4096` causes dense `eigh` latency to exceed seconds and memory to exceed 128 MB per subgraph, making recursive `k`-way partitioning unusable in online compiler passes.

### 3. Minimizing Raw Cut `cut(S, V \ S)` Instead of Conductance / Normalized Cut
- **Hypothesis:** Sweep prefix thresholds along `v_2` minimizing raw `cut(S_j, V \ S_j)` without volume normalization or balance constraints.
- **Observed Failure:** Raw cut is minimized by peeling off a single degree-1 or low-degree outlier vertex (`|S| = 1, |V \ S| = N - 1`), producing a `99.9% : 0.1%` GPU load imbalance that leaves 1 GPU completely idle and OOMs the other. Minimizing Cheeger conductance `phi(S) = cut(S, V \ S) / min(vol(S), vol(V \ S))` (paired with a balanced window for multi-GPU sharding) penalizes trivial cuts by dividing by `min(vol(S), vol(V \ S))`.
- **Exact `breaks_at`:** Any graph with a peripheral vertex of degree `d_min < cut_balanced` (every 2D mesh has corner vertices of degree `2`, immediately causing trivial `1 : (N-1)` collapse under raw cut minimization).
