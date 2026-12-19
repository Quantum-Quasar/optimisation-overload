# Formal Proofs: DeepEP Low-Latency Decode All-to-All RDMA Dispatch & Combine Kernel Overlap

All 10 theorems are machine-checked in pure **Lean 4.36.0 core (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms)** in `proofs.lean`.

## Key Mathematical Results

1. **Exact $2\times$ Dispatch Wire Reduction (`fp8_dispatch_halves_wire_bytes`):**
   Quantizing dispatch activations from BF16 (2 bytes/elem) to FP8 E4M3 (1 byte/elem) halves the payload bytes $2 \cdot \text{wireBytes}(T, H, 1) = \text{wireBytes}(T, H, 2)$ before negligible block-scale metadata.
2. **IBGDA Proxy Elimination (`ibgda_eliminates_cpu_proxy_latency`):**
   Direct GPU-initiated RDMA puts eliminate host-CPU proxy wake-up and synchronization RTT ($t_{\text{wire}} \le t_{\text{wire}} + t_{\text{proxy}}$).
3. **Dual-Microbatch Overlap Dominance (`dual_microbatch_overlap_le_serial`, `overlap_strictly_beats_serial`, `balanced_overlap_halves_stage_latency`):**
   Overlapping microbatch $A$ communication with microbatch $B$ compute strictly reduces latency whenever $t_{\text{comm}} > 0$ and $t_{\text{comp}} > 0$, achieving an exact $2\times$ stage speedup at balanced load ($t_{\text{comm}} = t_{\text{comp}}$).
4. **Zero-SM-Stealing Advantage (`sm_stealing_reduces_compute_sms`, `zero_sm_hook_preserves_all_sms`):**
   Background RDMA hooks consume `0` SMs, preserving all $S_{\text{total}}$ SMs for MoE GEMMs, whereas SM-stealing persistent comm kernels strictly degrade compute throughput.
5. **Exact Combine & Atomic Counter Invariants (`atomic_counter_done_iff_zero_remaining`, `combine_reduction_order_invariant`, `dual_microbatch_conserves_tokens`):**
   Arrival-order-agnostic atomic counters and commutative combine reduction preserve exact token conservation and combine parity.
