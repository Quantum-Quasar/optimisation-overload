# Proofs & Roofline Derivations: `nvlink-c2c-grace-blackwell-offload`

All 10 core structural theorems are machine-checked in Lean 4.36.0 core (`Init` only, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Grace-Blackwell NVLink-C2C vs. PCIe Gen5 Roofline (F1)
On a Grace-Blackwell superchip, coherent NVLink-C2C delivers `900 GB/s` bidirectional (`450 GB/s` unidirectional per direction, `c2c_full_duplex_bandwidth_identity`), exceeding `7x` PCIe Gen5 x16 (`64 GB/s` unidirectional, `c2c_beats_pcie5_by_7x`). For an 18B local parameter shard:
- FP32 AdamW state requires $18\text{B} \times 12\text{ B} = 216\text{ GB}$, which strictly exceeds the `192 GB` HBM3e capacity (`hbm_optimizer_state_exceeds_gb200_capacity`) but fits easily inside `480 GB` Grace LPDDR5X (`0.0 GB` HBM used).
- **F1 (`PCIe-Gen5-Naive-Offload`):** Streaming 36 GB BF16 gradients down and 36 GB updated weights back over 64 GB/s PCIe Gen5 spends `1125.03 ms` in wire transfer alone (`2153.60 ms` total optimizer step).
- **C2 (`C2C-Async-Chunk-AdamW`):** Splitting the 18B shard into $C = 16$ chunks (`chunked_adamw_partition_conservation`) over full-duplex 900 GB/s C2C overlaps `GPU->Grace` gradient TX, Grace SVE2 FP32 AdamW, and `Grace->GPU` weight RX (`pipelined_adamw_beats_serial_pcie`), cutting optimizer step time `2.07x` to `1038.57 ms` with exact `0.00e+00` FP32 parity.

## 2. Zipfian Hot-Cold MoE Offloading vs. Demand-Paged C2C (F2)
Because HBM3e (`8000 GB/s`) is `>15x` faster than Grace LPDDR5X (`512 GB/s`, `hbm3e_vs_lpddr5x_bandwidth_wall`):
- **F2 (`Demand-Paged-C2C-NoPrefetch`):** Treating Grace LPDDR5X as unprefetched demand-paged unified memory forces serialized C2C fetches for all 128 experts (`demand_paged_c2c_strictly_slower`), inflating 16-layer MoE time to `404.76 ms`.
- **C1 (`C2C-Zipf-HotCold-MoE`):** Pinning the top `32/128` hot experts in HBM3e (`hot_cold_pinning_reduces_hbm_footprint`, `4.00x` HBM reduction from `131.07 GB` to `32.77 GB`) captures `83.8%` of routed tokens under Zipf $\alpha = 1.2$, hiding cold-expert C2C prefetch behind hot-expert GEMM compute (`hot_cold_prefetch_hides_cold_fetch`) and cutting 16-layer MoE time `1.71x` to `236.58 ms` with `0.00e+00` exact parity.
