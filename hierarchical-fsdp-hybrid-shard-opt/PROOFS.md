# Proofs & Complexity Derivations: `hierarchical-fsdp-hybrid-shard-opt`

All 10 core structural theorems are machine-checked in Lean 4.36.0 core (`Init` only, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Exact Two-Level HSDP Gradient-Averaging Invariance
For any divisor factorization $N = S \cdot R$ (`hsdp_factorization_identity`), HSDP replaces flat global AllReduce/FSDP with:
1. Intra-group `ReduceScatter(S)` summing local gradients into $S$ parameter shards.
2. Inter-replica `AllReduce(R)` averaging each GPU's $1/S$-sized shard across the $R$ replica groups.
3. Intra-group `AllGather(S)`.

By associativity and commutativity of addition (`hsdp_two_level_sum_conservation`), the reconstructed gradient equals the exact global mean across all $N$ GPUs (`relL2 = 1.57e-16` in FP64).

## 2. Rack-Scale Bandwidth Cliff & Exact $S^* = 64$ Optimality
Consider $N = 1024$ GPUs with $G_{\text{node}} = 8$ ($900\text{ GB/s}$), $G_{\text{rack}} = 64$ ($100\text{ GB/s}$), and cross-rack WAN ($12.5\text{ GB/s}$, $8\times$ cliff, `rack_cliff_bandwidth_dominance`) training a 70B model ($\Psi = 70\text{B}$, $1120\text{ GB}$ total state, $56\text{ GB}$ available HBM):
- **F2 (`S=1` Pure DDP, `S=8` Node-Only):** Violate HBM feasibility (`1120 > 56`, `1120 > 8 * 56`, `hbm_feasibility_threshold_70b`).
- **F1 (`S=1024` Flat FSDP):** Forces all $3 \Psi_{\text{bytes}} \approx 419.59\text{ GB}$ of AllGather/ReduceScatter traffic over the $12.5\text{ GB/s}$ WAN cliff (`34058.71 ms` step time).
- **C1 (`Exact-HSDP-Cliff-Optimizer`, $S^* = 64, R^* = 16$):** Keeps 100% of FSDP AllGather/ReduceScatter inside the $100\text{ GB/s}$ rack and shrinks cross-rack WAN AllReduce volume by $S^* = 64\times$ to just $2 \frac{R-1}{R} \frac{\Psi_{\text{bytes}}}{64} = 4.10\text{ GB}$ (`102.3x` WAN reduction, `flat_fsdp_wan_wall_strictly_worse`, `wan_allreduce_volume_monotonic`), cutting step time `6.50x` to `5243.32 ms`.

## 3. Bucketed Asynchronous WAN AllReduce (`Overlapped-HSDP-Bucket-AR`)
Splitting the $4.10\text{ GB}$ sharded WAN AllReduce into $B = 16$ gradient buckets overlapped with backward compute hides $(B-1)/B = 93.75\%$ of WAN latency (`bucket_overlap_reduces_exposed_ar`, `zero_exposed_wan_when_window_sufficient`), cutting exposed comm from `328.12 ms` to `20.51 ms` (`4935.71 ms` step time, `6.90x` speedup over Flat FSDP).
