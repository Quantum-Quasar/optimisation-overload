# Topology-Aware Gang Scheduling with Conservative Easy-Backfilling

Evaluates topology-aware gang scheduling and conservative Easy-Backfilling on a 4096-GPU cluster (16 NVLink pods × 256 GPUs) serving heterogeneous 8–4096 GPU training workloads.

## Pathways Tested
- **Novel Algorithm 1 (`TopoAware-Conservative-EasyBackfill`)**: Maintains a topology-aligned shadow reservation for the head-of-line (HoL) gang job and backfills strictly locality-aligned jobs finishing before $t_{\text{res}}$ or on disjoint pods.
- **Novel Algorithm 2 (`SlackAware-PodPack-Backfill`)**: Adds best-fit pod packing (preserving clean 256-GPU pods for 512–4096 GPU jobs) and duration-prioritized conservative backfilling.
- **Dead End D1 (`Strict-FIFO-Gang`)**: Head-of-line blocking drains the entire cluster while waiting for large jobs.
- **Dead End D2 (`TopologyBlind-Greedy-Backfill`)**: Scatters jobs across arbitrary pods, incurring cross-spine AllReduce fragmentation slowdown.
- **Dead End D3 (`NonConservative-SJF-Starvation`)**: Greedy SJF without HoL shadow reservation starves 1024–4096 GPU training jobs.

## Reproduction
```bash
python3 gpu-cluster-gang-sched-backfill/verify.py
pytest -q gpu-cluster-gang-sched-backfill/
/usr/bin/lean gpu-cluster-gang-sched-backfill/proofs.lean
```
