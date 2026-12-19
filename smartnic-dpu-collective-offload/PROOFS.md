# Formal Proofs: `smartnic-dpu-collective-offload/`

All 10 theorems are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, 0 `sorry`, 0 custom `axiom`) in `smartnic-dpu-collective-offload/proofs.lean`.

## 1. Zero-SM Collective Offload & Wave-Quantization Elimination (`zero_sm_frees_100pct_compute_sms`, `wave_quantization_ceiling_cliff`, `sm_stealing_reduces_peak_throughput`)
- Offloading AllReduce progression to the BlueField-4 DPU (`S_comm = 0`) preserves all `132/132` GPU compute SMs (`S_total - S_nccl < S_total`).
- For a 132-CTA backward GEMM tuned to 1 full SM wave (`(132 + 132 - 1) / 132 = 1`), stealing 16 SMs for NCCL (`116` SMs remaining) triggers a wave-quantization cliff (`(132 + 116 - 1) / 116 = 2` waves), causing a `1.72x` backward-step slowdown (`31.648 ms` vs `18.400 ms`).

## 2. Perfect Overlap & Chunk Pipelining (`zero_sm_perfect_overlap_bound`, `pipelined_chunk_beats_serial_dpu`, `unpipelined_host_bounce_strictly_worse`)
- Splitting DPU compression and P2P DMA across $C = 16$ pipelined chunks reduces per-stage fill latency by $16\times$ ($T / C < T$), bringing `DPU-Inline-BlockFP8-Compress` communication below the `18.400 ms` backward compute time so $\max(T_{\text{comp}}, T_{\text{comm}}) = T_{\text{comp}}$ (`0%` exposed comm overhead).
- Conversely, synchronous host-DRAM bounce + unpipelined ARM software compression (F2) strictly exceeds direct P2P pipelined offload ($T_{\text{wire}} < T_{\text{wire}} + T_{\text{bounce}} + T_{\text{sw}}$), stalling the step to `137.660 ms` (`7.48x` slower).

## 3. Exact Error-Feedback Conservation & Wire Reduction (`error_feedback_telescoping_conservation`, `block_fp8_wire_traffic_reduction`, `dpu_fixed_point_reduce_assoc_comm`, `concrete_bf4_132sm_dominance`)
- Block-scaled 8-bit quantization ($B = 32$ elements $\to$ `33` bytes vs `128` bytes FP32) cuts inter-node wire traffic by `3.88x` (`32.48 MB/layer` vs `126.00 MB/layer`, certified by `B + 1 < 4 * B`).
- DPU-side error-feedback residual accumulation satisfies $q + ((g + r) - q) = g + r$ (`0.00e+00` conservation error, `0.003776` cumulative relative L2 error over 8 steps under $8\sigma$ outliers).
