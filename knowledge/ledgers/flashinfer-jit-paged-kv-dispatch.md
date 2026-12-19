# Ledger — `flashinfer-jit-paged-kv-dispatch`

| Method | Role | Verdict |
| :--- | :--- | :--- |
| `Algo-A1-JIT-WorkBalanced-SplitKV` | Fixed-tile work-balanced KV splitting | **VERIFIED** (>10x speedup) |
| `Algo-A2-Adaptive-1Wave-JIT-Planner` | SM-filling 1-wave JIT dispatch planner | **VERIFIED** (>15x speedup) |
| `DeadEnd-D1-Static-1CTA-Per-Req` | 1 CTA per sequence regardless of length | **FALSIFIED** (4x+ load imbalance on 16k straggler) |
| `DeadEnd-D2-Fixed-Split4` | Uniform 4-way split across all lengths | **FALSIFIED** (under-splits long, over-splits short) |
