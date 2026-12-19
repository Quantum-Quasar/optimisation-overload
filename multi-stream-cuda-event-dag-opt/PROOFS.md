# Formal Proofs: Critical-Path List-Scheduling of Multi-Stream CUDA Event DAGs

All 10 theorems are machine-checked in `proofs.lean` using pure Lean 4.36.0 core (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## Theorem Summary

1. **`engine_lb_le_single_stream`**: The 3-engine hardware lower bound $\max(W_{\text{comp}}, W_{\text{copy}}, W_{\text{coll}}) \le W_{\text{comp}} + W_{\text{copy}} + W_{\text{coll}}$.
2. **`makespan_ge_critical_path`**: Every valid schedule makespan is bounded below by the DAG critical-path length.
3. **`multi_engine_strictly_beats_single_stream`**: Whenever $\ge 2$ engines have non-zero work, ideal multi-engine overlap strictly beats single-stream serialization.
4. **`three_engine_max_overlap_3x`**: Maximum theoretical overlap across 3 hardware engines is strictly bounded by $3\times$.
5. **`global_barrier_penalty_exact`**: Serializing two concurrent stages $a, b$ with a global barrier $g$ (`cudaDeviceSynchronize`) incurs exact overhead $\min(a, b) + g$ above overlapped $\max(a, b)$ (Dead End D2).
6. **`transitive_reduction_reduces_overhead`**: Removing any redundant cross-stream event strictly reduces total event-sync overhead.
7. **`stream_explosion_overhead_pos`**: Allocating $N > 4$ CUDA streams incurs strictly positive arbitration overhead (Dead End D3).
8. **`bounded_stream_pool_zero_overhead`**: Capping the stream pool at $N \le 4$ streams incurs strictly $0$ extra-stream arbitration overhead (`CP-EventDAG-ListSched` & `SlackAware-StreamPool-Opt`).
9. **`balanced_three_engine_exact_3x`**: A balanced 3-engine pipeline ($W_{\text{comp}} = W_{\text{copy}} = W_{\text{coll}} = W$) achieves exact $3\times$ theoretical overlap.
10. **`zero_starvation_strict_improvement`**: Eliminating non-zero stream starvation strictly reduces schedule makespan.

## Verification
```bash
/usr/bin/lean multi-stream-cuda-event-dag-opt/proofs.lean
```
