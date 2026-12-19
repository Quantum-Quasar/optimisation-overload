# XLA GSPMD Sharding Propagation ILP (`xla-spmd-sharding-propagation-ilp`)

Models HLO graph sharding assignment across an 8-device NVLink mesh using exact chain DP/ILP (`Algo-A1`) and HBM-capped ILP (`Algo-A2`), falsifying fully replicated (`DeadEnd-D1`) and greedy per-op (`DeadEnd-D2`) sharding heuristics.
