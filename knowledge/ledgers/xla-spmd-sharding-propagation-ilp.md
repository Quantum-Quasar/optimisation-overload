# Ledger — `xla-spmd-sharding-propagation-ilp`

| Method | Role | Verdict |
| :--- | :--- | :--- |
| `Algo-A1-Exact-ILP-DP-Sharding` | Exact DP/ILP chain sharding solver | **VERIFIED** |
| `Algo-A2-Memory-Capped-ILP` | HBM-constrained DP/ILP sharding | **VERIFIED** |
| `DeadEnd-D1-Fully-Replicated` | Zero-sharding replicated baseline | **FALSIFIED** (peak HBM & latency 5x+ worse) |
| `DeadEnd-D2-Greedy-Per-Op` | Local per-op sharding without reshard cost | **FALSIFIED** (triggers excessive inter-op AllGather/AllToAll) |
