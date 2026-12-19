# Graveyard — Quantitative Failure Modes & Rejected Heuristics

### 1. Naive Greedy Coloring / Linear-Scan Failure on 4-Cycles (`C4`) and Diamonds
- **Hypothesis:** Assign physical registers greedily in linear/lexicographical order without Kempe's simplification stack or interference graph coloring.
- **Observed Failure:** On a 4-cycle `0-1-2-3-0` (chromatic number `chi = 2`) with `K = 2`, greedy coloring in order `0, 2, 1, 3` assigns `col(0)=0, col(2)=1`, forcing both `1` and `3` to see colors `{0, 1}` and spill (`2` spills on a `2`-colorable graph!). Similarly, on our `64..256` vreg fused kernels, Naive Linear-Scan incurs **59 total spills / 157 memory ops** vs **50 spills / 107 memory ops** for Briggs Optimistic (**31.8% higher spill traffic**).
- **Exact `breaks_at`:** Any even cycle `C_{2m}` (`m >= 2`) or diamond subgraph colored in non-bipartite order fails at `K = 2`.

### 2. Pessimistic Chaitin Unnecessary Spills (`deg(v) >= K` When Distinct Neighbor Colors `< K`)
- **Hypothesis:** Immediately mark a node `v` as spilled as soon as every remaining node in the interference graph has `deg(v) >= K` (Chaitin 1982 original algorithm).
- **Observed Failure:** On `C4` (`K = 2`) and the 6-node bipartite diamond (`K = 2`), every vertex has `deg >= 2`, so Chaitin pessimistic immediately spills `>= 1` variable even though two non-adjacent neighbors share a color and a valid `2`-coloring exists with `0` spills. Across our `64..256` vreg fused kernels, Chaitin pessimistic incurs **56 spills / 114 mem ops** vs **50 spills / 107 mem ops** for Briggs optimistic (`+12.0%` unnecessary spills).
- **Exact `breaks_at`:** Any `K`-colorable graph with minimum degree `delta(G) >= K` (e.g., `C4` at `K = 2`, octahedral graph `K_{2,2,2}` at `K = 3`).

### 3. Aggressive (Unconstrained) Move Coalescing Increasing Chromatic Number
- **Hypothesis:** Coalesce every non-interfering `MOV(u, v)` pair aggressively before simplification to eliminate all register-to-register copies.
- **Observed Failure:** Merging two non-interfering nodes `u` and `v` creates a super-node whose neighborhood is `N(u) U N(v)`. On a `2`-colorable path/cycle with a `MOV` edge between two opposite-parity vertices, aggressive coalescing creates an odd cycle (`K_3`), raising the chromatic number from `2` to `3` and turning a `0`-spill kernel into a `1`-spill kernel!
- **Exact `breaks_at`:** Merging `(u, v)` whenever `|N(u) U N(v)|` contains `>= K` significant-degree (`deg >= K`) neighbors violates Briggs's conservative criterion and can introduce new spills.

### 4. Online LRU / FIFO Spill Eviction Thrashing Under High Register Pressure
- **Hypothesis:** Use simple recency (LRU) or arrival-order (FIFO) eviction in the local spill scheduler instead of computing next-use distances.
- **Observed Failure:** On fused FlashAttention/GEMM tile waves where a running accumulator is reused shortly after a transient intermediate, LRU and FIFO evict live values needed 2–4 instructions later while retaining dead-soon or far-next-use values. Across `64..256` vregs (`K = 8, 16, 32`), LRU triggers **266 memory ops** and FIFO triggers **302 memory ops**, whereas Belady's MIN requires only **118 memory ops** (**55.6% less traffic than LRU, 60.9% less than FIFO**).
- **Exact `breaks_at`:** Any cyclic live-range working set of size `W > K` causes LRU to thrash on every cycle while Belady evicts the farthest-next-use entry.
