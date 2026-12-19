# Ledger — `cuda-ptx-async-cp-pipeline-depth`

| Method | Role | Verdict |
| :--- | :--- | :--- |
| `Algo-A1-SpillAware-Optimal-Stages` | Spill-bounded optimal cp.async stage count | **VERIFIED** |
| `Algo-A2-LittleLaw-4Stage` | Little's-Law 4-stage occupancy-preserving pipeline | **VERIFIED** |
| `DeadEnd-D1-Sync-1Stage` | Synchronous 1-stage load-compute baseline | **FALSIFIED** (exposed 420-cycle GMEM stall) |
| `DeadEnd-D2-MaxSmem-7Stage-Spill` | Maximize stages up to SMEM limit | **FALSIFIED** (triggers local-memory register spills) |
