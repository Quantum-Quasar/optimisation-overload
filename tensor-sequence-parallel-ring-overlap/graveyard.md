# Graveyard: Failed & Rejected Designs (`tensor-sequence-parallel-ring-overlap`)

Every rejected design below is paired with its exact quantitative `breaks_at` threshold verified by `sim.py` and `verify.py`.

## 1. Naive Fixed Over-Chunking (`S = 64` or `S >= 17` on Short Sequences)
- **Kind:** `overhead_exceeds_gain`
- **Strategy:** Hard-code a fine-grained micro-tile count (`S = 64`) across all sequence lengths to maximize theoretical ring overlap without solving for `S* = sqrt(W_hid / tau)`.
- **Breaks At:** On `TP=8, H=4096, L=4096` (`H100 NVLink 4.0`), speedup collapses from **`1.379×`** at `S* = 4` (`264.0 us`) to **`1.016×`** at `S = 16`, drops below monolithic at **`S >= 17`** (`0.808×` at `S = 24`, `0.669×` at `S = 32`), and degrades to **`0.393×`** (`927.2 us` vs `364.1 us` monolithic — **`2.55×` slower**) at `S = 64`. Across all 9 `L = 4096` configurations, `S = 64` is slower than monolithic (`0.39×–0.70×`).
- **Root Cause:** Formalized in `over_chunking_latency_wall` (`proofs.lean`): once `S * tau > W_hid`, cumulative per-tile kernel launch and NVLink ring barrier overhead exceeds the entire hideable communication time, compounded by small-M (`L/S = 64 < 128` tokens) Tensor Core wave-quantization underutilization.
- **Salvage:** Fine tiling (`S = 24..34`) is genuinely optimal only at long contexts (`L = 65536`, `H >= 8192`) where `W_hid` is large and `L/S >= 1900` tokens preserves 100% Tensor Core occupancy.

## 2. Low-Bandwidth PCIe5 / Cross-Node Ring Overlap Without Interconnect Scaling (`B_link = 50 GB/s`)
- **Kind:** `hardware_wall`
- **Strategy:** Deploy `TileOverlap-TPSP` with `TP = 8` across PCIe Gen5 (`50 GB/s` effective ring bandwidth) expecting zero-waste hidden communication.
- **Breaks At:** Hardware roofline ridge shifts from `H_ridge = 3,281` (NVLink 4.0 `400 GB/s`) to **`H_ridge = 26,250`** (`> 16,384`, Theorem `zero_waste_hardware_ridge_condition`). Across `H in {4096, 8192, 16384}` at `L = 16384, TP = 8`, pure ring communication (`2,348.8–9,395.2 us`) strictly exceeds GEMM compute (`366.5–5,864.1 us`), leaving `compute_bound_hidden = False` and exposing `37.6%–84.4%` of collective time even at optimal `S*`.
- **Salvage:** Pipelining still hides the compute side (`1.10×–1.53×` speedup over monolithic), but cannot achieve zero-waste communication hiding.
- **Closeness:** Requires either NVLink-class intra-node fabric (`B_nv >= 300 GB/s`), smaller TP degree (`TP = 2`, where `H_ridge = 3,750 < 4,096`), or FP8/INT8 quantized AllGather (`2×` lower comm bytes).

## 3. Monolithic Unpipelined Megatron TP-SP (`S = 1`)
- **Kind:** `known_barrier`
- **Strategy:** Execute full-tensor ring AllGather before ColumnParallel GEMM and full-tensor ReduceScatter after RowParallel GEMM (`S = 1`).
- **Breaks At:** Exposes `100%` of ring collective traffic on the critical path (`1.38×–1.65×` slower than `TileOverlap-TPSP` at `TP=8, H=4096`), and materializes the entire gathered `[L, H]` activation workspace (`2,048.0 MB` per GPU at `H=16384, L=65536` vs `120.5 MB` — **`17.0×` larger** transient buffer than `TileOverlap-TPSP`'s 2-tile double buffer).
- **Salvage:** Still the simplest fallback when `L <= 512` (inference decode / tiny micro-batches) where `W_hid <= tau` forces `S* = 1`.

## 4. Replicated TP Without Sequence Parallelism (No-SP)
- **Kind:** `hardware_wall`
- **Strategy:** Overlap TP AllReduce/AllGather while keeping LayerNorm, Dropout, and residual activations replicated across all `TP` GPUs.
- **Breaks At:** Violates the `1/TP` activation memory bound (`activation_memory_reduction_one_over_tp` in `proofs.lean`): at `TP=8, H=16384, L=65536`, persistent non-SP activation memory reaches **`8,192.0 MB/layer`** (**`640.0 GB`** across an 80-layer model — `8×` over H100 80GB HBM capacity), whereas TP+SP reduces this to **`1,024.0 MB/layer`** (**`80.0 GB`** total, exact `8×` reduction).
- **Salvage:** Only viable for short sequences (`L <= 2048`) or small models (`H <= 2048`) where activation footprint is negligible compared to weights.
