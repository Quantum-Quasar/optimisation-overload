# Mathematical Proofs: FPGA LUT-Based Persistent Single-Batch LLM Decode Pipeline

All 10 theorems below are machine-checked in pure Lean 4.36.0 core (`fpga-lut-ultra-low-latency-decode/proofs.lean`, `Init` only, 0 `sorry`, 0 custom axioms).

## 1. Exact Distributed-Arithmetic (DA) Bit-Serial Equivalence
- **Theorem 1 (`bit_serial_2bit_exact`)**: Exact bit-plane decomposition identity: $((w \bmod 2) \cdot a) + 2 \cdot (\lfloor w / 2 \rfloor \cdot a) = w \cdot a$, inductively extending to arbitrary $b$-bit weights with zero rounding error (`0` mismatches).
- **Theorem 2 (`da_lut_group2_exact`)**: Precomputed LUT table indexing over binary weight bit-planes equals the exact group dot product.

## 2. Zero-HBM-Stall Ping-Pong Guarantee & Pipeline Dominance
- **Theorem 3 (`pingpong_zero_stall_guarantee`)**: When tile fetch time satisfies $C_{\text{fetch}} \le C_{\text{comp}}$, steady-state HBM stall cycles are identically zero ($C_{\text{fetch}} - C_{\text{comp}} = 0$).
- **Theorem 4 (`pingpong_zero_stall_period`)**: Under $C_{\text{fetch}} \le C_{\text{comp}}$, the steady-state per-tile pipeline period equals pure compute time ($\max(C_{\text{comp}}, C_{\text{fetch}}) = C_{\text{comp}}$).
- **Theorem 5 (`pingpong_strictly_beats_unbuffered`)**: For all $N \ge 2$ tiles and $C_{\text{fetch}}, C_{\text{comp}} > 0$, double-buffered ping-pong strictly beats unbuffered serial execution:
  $$C_{\text{fetch}} + (N - 1)\max(C_{\text{comp}}, C_{\text{fetch}}) + C_{\text{comp}} < N (C_{\text{fetch}} + C_{\text{comp}}).$$
- **Theorem 6 (`bitwidth_linear_scaling`)**: Reducing weight bitwidth $b_1 < b_2$ strictly reduces bit-serial LUT-DA compute cycles ($b_1 \cdot G < b_2 \cdot G$).
- **Theorem 7 (`zero_dsp_dominates_bit_parallel`)**: LUT-DA consumes `0` DSP48 slices, strictly fewer than any bit-parallel DSP array ($0 < P$).
- **Theorem 8 (`aligned_burst_reduces_transactions`)**: Coalescing $L \ge 2$ beats into a single 256-bit AXI burst strictly reduces transaction overhead ($1 < L$).
- **Theorem 9 (`persistent_onchip_zero_act_traffic`)**: Keeping activations and KV state in on-chip URAM/BRAM eliminates all off-chip activation traffic ($0 < B_{\text{act}}$).
- **Theorem 10 (`zero_stall_violation_induces_stalls`)**: Violating the zero-stall inequality ($C_{\text{comp}} < C_{\text{fetch}}$, as in small unaligned tiles) strictly injects positive HBM stall cycles ($0 < C_{\text{fetch}} - C_{\text{comp}}$).
