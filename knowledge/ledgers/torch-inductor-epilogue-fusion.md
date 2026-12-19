# Ledger — `torch-inductor-epilogue-fusion`

| Method | Role | Verdict |
| :--- | :--- | :--- |
| `Algo-A1-Persistent-Epilogue-Reduction-Fusion` | Single-kernel fused pointwise + RMSNorm | **VERIFIED** (69.2% DRAM reduction) |
| `Algo-A2-Recomputed-Mask-SinglePass-Fusion` | Recomputed dropout mask single-pass fusion | **VERIFIED** (73.1% DRAM reduction) |
| `DeadEnd-D1-Eager-Unfused` | 5 separate eager kernels (13 DRAM passes) | **FALSIFIED** (3.25x+ excess DRAM traffic) |
| `DeadEnd-D2-Pointwise-Only` | Breaks fusion boundary before reduction | **FALSIFIED** (materializes intermediate tensor) |
