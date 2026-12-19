# Mathematical Proofs — `cpu-amx-bf16-fp8-moe-hybrid/`

All 8 theorems below are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms) in `cpu-amx-bf16-fp8-moe-hybrid/proofs.lean`.

## 1. Activation vs. Weight Transfer Crossover (`activation_vs_weight_transfer_crossover`) — F1 Dead-End Certificate
Executing cold experts in-place on CPU-AMX transfers only compact hidden-state activations ($B_c \cdot A_{\text{bytes}}$) over PCIe/CXL rather than streaming active cold expert weights ($E_c \cdot W_{\text{exp}}$) to the GPU. Whenever $B_c \cdot A_{\text{bytes}} < E_c \cdot W_{\text{exp}}$, in-place CPU execution strictly saves $E_c \cdot W_{\text{exp}} - B_c \cdot A_{\text{bytes}} > 0$ bytes/layer (`2.33 MB/L` vs `1704.90 MB/L` = `733.0x` reduction on 235B MoE).

## 2. Asynchronous Overlap & Bounded Sync Tax (`async_overlap_beats_serialized`, `microbatch_overlap_with_sync_tax`) — F2 Dead-End Certificate
- Overlapping GPU hot-expert execution ($t_{\text{gpu}} > 0$) with CPU-AMX cold-expert + PCIe/CXL execution ($t_{\text{cold}} > 0$) achieves $\max(t_{\text{gpu}}, t_{\text{cold}}) < t_{\text{gpu}} + t_{\text{cold}}$, saving $\min(t_{\text{gpu}}, t_{\text{cold}})$.
- Even under a bounded micro-batch synchronization tax $s < \min(t_{\text{gpu}}, t_{\text{cold}})$, $\max(t_{\text{gpu}}, t_{\text{cold}}) + s < t_{\text{gpu}} + t_{\text{cold}}$ strictly beats serialized fallback (`57.88 ms` vs `83.03 ms` = `1.43x` speedup).

## 3. Intel AMX Tile Dominance over AVX-512 (`amx_tile_speedup_over_avx512`) — F3 Dead-End Certificate
When AMX BF16/FP8 throughput satisfies $R_{\text{amx}} \ge 2 R_{\text{avx}} > 0$ (on dual-socket Granite Rapids, `160 TFLOPS = 8 * 20 TFLOPS`) and cold workload $W \ge R_{\text{amx}}$, cold-expert compute latency satisfies $\lfloor W / R_{\text{amx}} \rfloor < \lfloor W / R_{\text{avx}} \rfloor$.

## 4. HBM Pinning, Route Conservation, Dual-Path Bandwidth & Concrete Bounds (`gpu_hbm_pinning_budget_safety`, `token_partition_conservation`, `cxl_pcie_dual_path_bandwidth`, `concrete_235b_moe_hybrid_bounds`)
- Pinning top-16 hot experts out of 128 reduces GPU expert weights from `196,608 MiB` (overflowing 80 GB HBM) to `24,576 MiB` (`53,248 MiB <= 81,920 MiB` total with dense+KV).
- Hot/cold route partitioning conserves all $B \cdot k$ token-expert routes ($n_{\text{hot}} + (T - n_{\text{hot}}) = T$, verified with `0.00e+00` FP64 max diff).
- Dual-path PCIe Gen5 (`64 GB/s`) + CXL (`64 GB/s`) yields `128 GB/s > 64 GB/s`.
