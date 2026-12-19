# Ledger: In-Memory Peer-Replica Checkpointless Training Recovery (<10s at 32K-GPU Scale)
- **Directory:** `elastic-cluster-checkpointless-rec/`
- **Audit Section(s):** `Wave 44 — In-Memory Peer-Replica Checkpointless Training Recovery (<10s at 32K-GPU Scale)`
- **Verification Contract:** `python3 elastic-cluster-checkpointless-rec/verify.py` (`PASS`)
- **Last Updated:** Wave 44 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`RDMA-PeerMirror-Sub10s`** (Rack-Disjoint ZeRO-3 RDMA Weight+Optimizer Mirroring + Local Subgroup Repair) | `[PROMISING]` | **`4.850 s`** p99/max recovery at 32K GPUs (**`53.96x`** vs F1, **`12.32x`** vs F2), **`0.9940`** ETTR (**`+21.1` pts** vs F1), **`0`** bit mismatches | **Yes** (`0` mismatches across 16/16 shards; 10 Lean 4 theorems) | Breaks only if two simultaneous rack failures hit both primary and mirror racks of the same shard |
| **`Elastic-ShrinkGrow-StepGuard`** (Immediate Elastic DP-Group Shrink + Exact Micro-Batch Accumulation Scaling) | `[PROMISING]` | **`3.326 s`** p99/max recovery (**`78.69x`** vs F1), **`0.9944`** ETTR, exact global batch invariance (`7680 == 7680`) | **Yes** (exact `D*B*A = D'*B*A'` identity) | Requires `DP_new` to divide `DP_orig * grad_accum_orig` for exact integer accumulation scaling |
| **`Sync-PFS-Checkpoint-Reload`** (F1) | `[NOT PROMISING]` | `261.724 s` p99 recovery (`53.96x` slower), `100` lost steps/failure, `0.7830` ETTR | Yes (PFS read storm) | 32K-node thundering-herd PFS contention + periodic checkpoint stalls (`checkpointless_ettr_beats_periodic_pfs`) |
| **`Full-Cluster-Cold-NCCL-Reinit`** (F2) | `[NOT PROMISING]` | `59.770 s` p99 recovery (`12.32x` slower, violates `<10s` SLA by 6x) | Yes (global rendezvous wall) | Global 32K-rank TCPStore + IB QP teardown/re-creation dominates recovery (`local_comm_repair_beats_global_reinit`) |

## Reusable Verified Primitives (For Other Problems)
- **`verify_peer_replica_bit_exactness` (`elastic-cluster-checkpointless-rec/simulator.py`)**: Rack-disjoint ZeRO-3 shard mirroring topology guaranteeing 0-mismatch single-rack fault tolerance.
- **`peer_mirror_survives_single_rack_failure` & `elastic_batch_size_invariance` (`elastic-cluster-checkpointless-rec/proofs.lean`)**: Machine-checked Lean 4.36.0 proofs of single-rack fault survival and exact global effective batch invariance under elastic DP resizing.
- **`local_comm_repair_beats_global_reinit` (`elastic-cluster-checkpointless-rec/proofs.lean`)**: Formal dominance proof for localized DP-subgroup communicator repair over global 32K-GPU rendezvous.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** Periodic synchronous Lustre/GPFS checkpointing every 200 steps + full 32K-GPU job restart and PFS reload (`Sync-PFS-Checkpoint-Reload`).
  - **`breaks_at`:** `32,768` GPUs with `45 min` MTBF and `16 TB` model+optimizer state on a shared `2 TB/s` PFS; thundering-herd metadata contention + job teardown drags recovery to `261.724 s` p99 and drops ETTR to `0.7830` (`-21.1` pts).
  - **`salvage`:** Asynchronous background PFS checkpoints remain useful solely for cold disaster recovery (full datacenter power loss) at coarse 30–60 minute intervals.
  - **`closeness`:** Viable only on `<256`-GPU clusters where MTBF exceeds 24 hours and PFS aggregate bandwidth exceeds `10 GB/s` per node.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Combining in-memory peer-replica weight pull with a full-cluster global 32K-GPU NCCL communicator teardown and cold re-initialization (`Full-Cluster-Cold-NCCL-Reinit`).
  - **`breaks_at`:** `N = 32,768` ranks; even though RDMA weight pull completes in `~1.0 s`, global TCPStore rendezvous and IB QP creation take `38–58 s`, pushing p99 recovery to `59.770 s` (`12.32x` slower than local subgroup repair).
  - **`salvage`:** The in-memory RDMA weight pull path is sound once paired with fault-tolerant local DP-subgroup communicator repair (`RDMA-PeerMirror-Sub10s`).
  - **`closeness`:** Sub-10s only at `<= 512` GPUs where global NCCL bootstrap finishes in `<4 s`.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `RDMA-PeerMirror-Sub10s` to `r = 3` Reed-Solomon erasure-coded peer memory pools to cut mirror RAM overhead from `1.0x` to `0.5x` per rank while surviving dual-rack failures.
- [ ] Compose `Elastic-ShrinkGrow-StepGuard` with `uec-ultra-ethernet-packet-spray/` for sub-second UEC path-table failover on node drop.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 44 (Elastic Checkpointless Training Recovery):** `[Empirical Note — Promising]` `RDMA-PeerMirror-Sub10s` + `Elastic-ShrinkGrow-StepGuard` achieves `4.850 s` / `3.326 s` p99 recovery at 32K GPUs (`53.96x` / `78.69x` faster than PFS reload), raising ETTR to `0.9940` (`+21.1` pts) with `0` bit mismatches and exact global batch invariance (`7680 == 7680`; 10 Lean 4 theorems verified). `[Empirical Note — Not Promising]` Periodic PFS reload stalls to `261.724 s` (`0.7830` ETTR) and global cold NCCL reinit stalls to `59.770 s` despite fast peer weight pulls.
