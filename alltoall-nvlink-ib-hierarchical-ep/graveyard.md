# Graveyard: Failed & Rejected Designs for Hierarchical MoE EP All-to-All

All failure modes below are quantitatively verified in `sim.py` (`probe_graveyard_failures()`) and checked by `verify.py` / `test_hierep.py`.

---

## G1: Applying Hierarchical Two-Hop All-to-All to Tiny-Batch Decode (`T = 1` token/GPU)
- **Kind:** `regime_inversion`
- **Strategy:** Always route through two-stage NVLink + IB hierarchical dispatch regardless of micro-batch size `T`.
- **Breaks at:** `T = 1` token/GPU at `EP = 256` (`H = 7168`, BF16 = `14.336 KB`/token). Flat All-to-All completes dispatch+combine in **`14.01 us`**, whereas `HierEP-AllToAll` takes **`15.36 us`** (**`+9.6%` latency regression**) because the extra NVLink hop latency (`alpha_nv = 1.5 us` per direction) exceeds the IB serialization time saved on a single token. Exact crossover occurs at **`T = 2` tokens/GPU** (proved formally in `small_batch_flat_beats_hier` and `flat_vs_hier_latency_crossover`).
- **Salvage:** Use a runtime batch-size dispatch threshold (`T >= 2` for `H = 7168` BF16; general condition `(V_flat - V_hier) / BW_ib > alpha_nv`) to select Flat for latency-bound single-token decode and `HierEP` for prefill/batched decode/training.

## G2: Token Deduplication Without Node-Limited Top-`M` Routing at Large EP (`EP = 1024`)
- **Kind:** `known_barrier`
- **Strategy:** Deduplicate tokens at the node boundary while keeping standard unconstrained uniform top-`k` (`k = 8`) routing across all `N_nodes = 128` nodes (`EP = 1024`).
- **Breaks at:** `N_nodes = 128`, `k = 8`. By birthday-paradox sparsity, nearly all 8 selected experts land on distinct nodes, collapsing the deduplication ratio from **`2.14x`** (with `M = 4`) down to **`1.024x`** and collapsing end-to-end speedup vs Flat from **`2.08x`** down to **`1.010x`** (negligible gain for added kernel complexity).
- **Salvage:** Token deduplication must be co-designed with node-limited routing (`M = 4`, as in DeepSeek-V3) to guarantee `>= k / M = 2.0x` IB volume reduction at arbitrary `EP` scale (`node_limited_deepseek_2x_guarantee`).

## G3: Single-Leader GPU Inter-Node Aggregation (Instead of Rail-Striped 8-GPU IB Dispatch)
- **Kind:** `hardware_wall`
- **Strategy:** Gather all 8 GPUs' tokens onto GPU 0 (node leader) over NVLink for global node-wide deduplication, then transmit all inter-node IB traffic through GPU 0's single 50 GB/s NIC.
- **Breaks at:** `G = 8` GPUs/node (`EP = 256`, `T = 4096`). Concentrating all 8 GPUs onto 1 NIC creates an exact **`8.0x`** IB serialization bottleneck (`4,232.6 us -> 33,860.5 us` IB dispatch time), making the design **`3.63x` slower than Flat All-to-All** (`leader_bottleneck_8x_rail_striped`).
- **Salvage:** Partition destination nodes across all 8 GPUs via rail-striped IB dispatch (each GPU drives its own 50 GB/s NIC in parallel) so aggregate node IB bandwidth scales to `8 * 50 = 400 GB/s`.

## G4: Naive Two-Hop Relay (No Token Deduplication, No NVLink-IB Pipeline Overlap)
- **Kind:** `overhead_exceeds_gain`
- **Strategy:** Perform sequential intra-node NVLink gather -> un-deduplicated inter-node IB All-to-All -> intra-node NVLink scatter without overlapping NVLink and IB stages.
- **Breaks at:** All EP scales `64..1024`. At `EP = 256` (`T = 4096`), Naive Two-Hop takes **`20,324.3 us`** vs Flat's **`18,230.5 us`** (**`+11.49%` regression**) and is **`2.33x` slower than `HierEP-AllToAll`** (`8,739.1 us`), because it pays full un-deduplicated IB volume plus two exposed sequential NVLink transfers (`hierep_strictly_dominates_naive_twohop`).
- **Salvage:** Requires both node-local deduplication (to cut IB volume) and chunked `C >= 4` NVLink-IB pipelining (to hide the `18x` faster NVLink fan-out behind IB).
