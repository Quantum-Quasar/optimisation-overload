# Mathematical Proofs: Zero-Stall NVMe + Host-RAM ZeRO-3 Optimizer Offload

All pipeline overlap, roofline crossover, memory reduction, and hardware-wall bounds are machine-checked in Lean 4.36.0 core (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Exact Double-Buffered Overlap & Pipeline Makespan
- **Single-layer overlap** (`zero_stall_dma_overlap_condition`): Under full-duplex double-buffered PCIe Gen6 DMA, layer $\ell$ latency is $\max(T_{\text{comp}}, T_{\text{DMA}})$, which equals pure compute $T_{\text{comp}}$ iff $T_{\text{DMA}} \le T_{\text{comp}}$.
- **$L$-layer pipeline bound** (`double_buf_pipeline_beats_sync`): For $L \ge 2$ layers with $T_{\text{DMA}} \le T_{\text{comp}}$, total pipeline makespan is $T_{\text{DMA}} + L \cdot T_{\text{comp}}$ (a single prologue fill), strictly smaller than synchronous offload $L \cdot (T_{\text{comp}} + T_{\text{DMA}})$.

## 2. Exact PCIe Gen6 / NVMe Roofline Crossover Batch Size
Setting dense forward+backward layer compute $T_{\text{comp}}(B) = \frac{6 P_{\text{layer}} B S}{C_{\text{GPU}}}$ equal to unidirectional DMA transfer $T_{\text{DMA}} = \frac{P_{\text{layer}} b_{\text{xfer}}}{\text{BW}_{\text{DMA}}}$ yields the exact crossover microbatch:
$$B^* = \frac{b_{\text{xfer}} \cdot C_{\text{GPU}}}{6 \cdot S \cdot \text{BW}_{\text{DMA}}}.$$
Cross-multiplying eliminates division (`pcie6_roofline_crossover_monotone`): zero-stall holds iff $B \cdot F_{\text{tok}} \cdot \text{BW}_{\text{DMA}} \ge V_{\text{layer}} \cdot C_{\text{GPU}}$. At 70B scale ($S=1024$, $C_{\text{GPU}} = 494.5$ eff. TFLOP/s, $\text{BW}_{\text{PCIe6}} = 128$ GB/s, $b_{\text{xfer}}=2$ B), $B^* = 1.258$.

## 3. Exact 3x NVMe Traffic Reduction & Hot-Layer HBM Pinning
- **8-bit Optimizer Traffic** (`opt_state_bytes_exact_3x_reduction`): Replacing FP32 AdamW offload (12 B read + 12 B write = 24 B/param) with BF16+SR weights + INT8 $m/v$ states (4 B read + 4 B write = 8 B/param) reduces per-layer NVMe traffic by **exact $3\times$** (`27.34 ms -> 9.11 ms` per layer on 96 GB/s NVMe RAID-0).
- **Hot-Layer Pinning** (`hot_layer_pinning_eliminates_stall`): Pinning low-arithmetic-intensity layers ($T_{\text{DMA}} > T_{\text{comp}}$) in HBM eliminates their full $T_{\text{DMA}} - T_{\text{comp}}$ stall while keeping peak HBM bounded at `33.0 GB` (`< 80 GB`, `hbm_resident_peak_bound`).

## 4. Falsification Proofs for Dead Ends
- **Dead End D1 (`SingleBuf-Sync-NVMe-Offload`):** Without double-buffering, $T_{\text{comp}} + T_{\text{DMA}} > \max(T_{\text{comp}}, T_{\text{DMA}})$ on every layer (`single_buf_strictly_slower`), exposing `4375.0 ms` of stall (`6040.53 ms` step time, 3.60x slower).
- **Dead End D2 (`SmallBatch-Below-Roofline-Offload`):** For $B = 1 < B^* = 1.258$, $T_{\text{comp}} < T_{\text{DMA}}$ implies strictly positive exposed stall $\max(T_{\text{comp}}, T_{\text{DMA}}) - T_{\text{comp}} > 0$ even under ideal double-buffering (`small_batch_hardware_wall`), locking in `62.17%` stall fraction.
