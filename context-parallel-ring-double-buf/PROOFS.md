# Proofs & Complexity Derivations: `context-parallel-ring-double-buf`

All 10 core structural theorems are machine-checked in Lean 4.36.0 core (`Init` only, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Exact Online-Softmax Ring Equivalence
Let the sequence $\{0, \dots, S-1\}$ be partitioned into $2P$ equal stripes of length $S/(2P)$. Rank $r \in \{0, \dots, P-1\}$ holds stripes $r$ and $2P - 1 - r$. Because every token index appears in exactly one stripe and modular ring traversal `(r - h) mod P` visits all $P$ ranks bijectively (`ring_hop_bijection_mod`), each query $q_i$ attends to the exact causal key set $\{k_j : j \le i\}$. Online-softmax rescaling $(m', l', o')$ is associative across arbitrary sub-chunk partitions (`online_softmax_denom_conservation`), giving exact FP64 parity (`relL2 < 5e-16`).

## 2. Zig-Zag Causal Load Balance vs. Contiguous Imbalance (F2)
Under zig-zag pairing, rank $r$ pairs stripe $r$ with stripe $2P - 1 - r$. The sum of stripe indices is invariant across ranks:
$$r + (2P - 1 - r) = 2P - 1 \quad \forall r < P$$
(`zigzag_stripe_pair_constant`), so every rank evaluates identically $\frac{1}{2} (S/P)^2$ causal attention pairs per hop (`load_imbalance_x = 1.00x`). By contrast, contiguous sharding assigns $[r S/P, (r+1) S/P)$ to rank $r$, forcing rank $P-1$ to compute $2P - 1$ half-blocks against the balanced average $P$ (`contiguous_causal_imbalance_strict`), creating a $(2P-1)/P = 31/16 = 1.9375\times$ straggler barrier wall at $P = 16$.

## 3. Double-Buffered 100% IB Latency Hiding vs. Single-Buffer Serialization (F1)
Let $T_{\text{comp}}$ be the balanced causal attention compute time per hop and $T_{\text{comm}} = \frac{2 (S/P) H_{kv} d \cdot b}{B_{\text{IB}}} + L_{\text{IB}}$ be the inter-node InfiniBand KV transfer time.
- **Single-Buffered (F1):** Reusing one KV buffer serializes compute and communication on $P-1$ hops: $T_{\text{F1}} = P T_{\text{comp}} + (P-1) T_{\text{comm}} > P T_{\text{comp}}$ (`single_buffer_strictly_slower_than_double`, `single_buffer_ring_layer_penalty`).
- **Double-Buffered (`DB-ZigZag-RingAttn`):** Maintaining `KV_curr` and `KV_next` overlaps hop $h+1$ RDMA `Isend/Irecv` with hop $h$ compute:
  $$T_{\text{C1}} = (P - 1)\max(T_{\text{comp}}, T_{\text{comm}}) + T_{\text{comp}}.$$
  Whenever $T_{\text{comm}} \le T_{\text{comp}}$, $T_{\text{C1}} = P T_{\text{comp}}$ (`double_buffer_perfect_overlap`, `double_buffer_ring_layer_bound`), hiding 100% of inter-node IB latency.

## 4. Adaptive Sub-Chunk Micro-Pipelining (`Adaptive-Chunk-RingCP`)
Partitioning each KV block into $C^* \ge 2$ sub-chunks reduces staging buffer memory from $2B$ to $2B / C^*$ (`adaptive_subchunk_buffer_reduction`, $16\times$ reduction from `128.00 MB` to `8.00 MB` at $C^* = 16$) while maintaining `100%` IB overlap whenever $T_{\text{wire}}/C^* + L_{\text{IB}} \le T_{\text{comp}}/C^*$. The regime breaks at ultra-short per-rank sequences ($S/P \le 512$ tokens at 50 GB/s IB) where $T_{\text{comm}} > T_{\text{comp}}$.
