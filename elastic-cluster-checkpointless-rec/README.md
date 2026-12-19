# Elastic Cluster Checkpointless Training Recovery (`elastic-cluster-checkpointless-rec/`)

## Problem Statement
At 32K-GPU scale ($N = 32,768 = \text{TP}8 \times \text{PP}16 \times \text{DP}256$, 45-minute MTBF, 1T-parameter 16 TB model+optimizer state), periodic synchronous Lustre/GPFS checkpointing loses ~100 steps per failure and triggers a 32K-node PFS read storm (~262s recovery), dropping Effective Training Time Ratio (ETTR) to `0.7830`. Even with in-memory weight replicas, cold-reinitializing the global 32K-GPU NCCL communicator takes ~60s, violating the sub-10s recovery SLA.

## Pathways & Headline Results
| Pathway | Verdict | p99 Recovery (s) | Max Recovery (s) | ETTR Goodput | Lost Steps | Exact? |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`RDMA-PeerMirror-Sub10s`** (Novel 1) | `[PROMISING]` | **4.850** (**53.96x** vs F1, **12.32x** vs F2) | **4.850** (`<10s` SLA) | **0.9940** (`+21.1` pts vs F1) | 1.0 | Bit-exact (`0` mismatches, 16/16 shards) |
| **`Elastic-ShrinkGrow-StepGuard`** (Novel 2) | `[PROMISING]` | **3.326** (**78.69x** vs F1) | **3.326** (`<5s` SLA) | **0.9944** | 1.0 | Exact batch invariance (`7680 == 7680`) |
| `Sync-PFS-Checkpoint-Reload` (F1) | `[NOT PROMISING]` | 261.724 | 261.724 | 0.7830 | 100.0 | Exact (261s PFS storm + 100 lost steps) |
| `Full-Cluster-Cold-NCCL-Reinit` (F2) | `[NOT PROMISING]` | 59.770 | 59.770 | 0.9768 | 1.0 | Exact (violates sub-10s SLA by 6x) |

## Reproduction
```bash
/usr/bin/lean elastic-cluster-checkpointless-rec/proofs.lean
python3 elastic-cluster-checkpointless-rec/verify.py
pytest -q elastic-cluster-checkpointless-rec/
```
