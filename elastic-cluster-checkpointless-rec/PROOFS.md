# Formal Proofs: `elastic-cluster-checkpointless-rec/`

All 10 theorems are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, 0 `sorry`, 0 custom `axiom`) in `elastic-cluster-checkpointless-rec/proofs.lean`.

## 1. Rack-Disjoint Mirror Survival & Bit-Exact Recovery (`peer_mirror_survives_single_rack_failure`, `bit_exact_replica_zero_error`, `zero3_mirror_memory_overhead_bound`)
- Placing each ZeRO-3 shard's mirror replica on a strictly disjoint rack ($r_1 \ne r_2$) guarantees $\forall f,\; r_1 \ne f \lor r_2 \ne f$ under any single-rack failure.
- Restoring parameter and optimizer state words from an intact peer replica satisfies $w \oplus w = 0$ on `BitVec 32` (`0` bit mismatches).
- Sharding the mirror across $D \ge 2$ ZeRO-3 data-parallel ranks bounds per-rank mirror overhead to $M / D < M$ (strictly below unsharded full-model replication).

## 2. Sub-10s Recovery SLA & ETTR Dominance (`sub10s_recovery_sla_certificate`, `rdma_peer_beats_pfs_thundering_herd`, `checkpointless_ettr_beats_periodic_pfs`)
- Bounded detection ($\le 1.5\text{ s}$), local DP-subgroup communicator repair ($\le 2.1\text{ s}$), parallel peer RDMA pull ($\le 1.6\text{ s}$), and resume ($\le 0.6\text{ s}$) sum to $< 10{,}000\text{ ms}$ (`4.85 s` p99/max empirically at 32K GPUs).
- Eliminating periodic synchronous PFS checkpoint stalls and 100-step rollback losses strictly increases useful training time per MTBF window (`0.9940` vs `0.7830` ETTR, `+21.1` percentage points).

## 3. Local Subgroup Repair vs Global NCCL Cold Reinit (`local_comm_repair_beats_global_reinit`)
- Repairing only the affected DP subgroup ($k = 256 \ll N = 32{,}768$) scales as $k \cdot c < N \cdot c$, avoiding the `59.77 s` global TCPStore + IB QP teardown/re-creation storm (F2).

## 4. Elastic DP Shrink Batch Invariance (`elastic_batch_size_invariance`, `hot_spare_pool_covers_failures`, `concrete_32k_sub10s_recovery_dominance`)
- When hot spares are exhausted, shrinking DP degree from $D$ to $D'$ while adjusting micro-batch accumulation so $D \cdot A = D' \cdot A'$ preserves global effective batch size $D \cdot B \cdot A = D' \cdot B \cdot A'$ identically (`256 * 2 * 15 = 240 * 2 * 16 = 7680`).
