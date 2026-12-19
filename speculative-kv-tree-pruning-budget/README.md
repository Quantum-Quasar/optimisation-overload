# Memory-Budget-Constrained Speculative Tree Pruning (`speculative-kv-tree-pruning-budget`)

**Wave 59 — Lab 5**: Memory-budget-constrained speculative tree pruning dynamically capping per-session verification tree width under high concurrent KV pressure (`86%–99.2%` KV utilization), achieving **0 KV OOM events**, **1.80x goodput vs AR**, and **+39.4% goodput vs Static Full-Tree**.

## Problem Statement

Tree-structured speculative decoding (Medusa/EAGLE, $W_{\max} = 32$) allocates temporary KV blocks for every candidate tree node. Under high batch concurrency (`B=48` sessions sharing a `96,000`-block KV cache), static full-tree expansion triggers `124` KV OOM preemption stalls (`79.6 ms` P99 latency), while naive `75%` hard cutoffs disable speculation completely and collapse to autoregressive throughput.

## Headline Results (`seed=42`, `800` steps, `B=48` heterogeneous sessions, `96K` KV blocks)

| Policy | Verdict | Goodput | Speedup vs AR | KV OOM Events | Preemptions | Mean Width | P99 Step | Mean KV Util |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Lagrange-Budget-TreePruner` | `[PROMISING]` | **`5,326.5 tok/s`** | **`1.80x`** | **`0`** | **`0`** | `30.4` | **`22.9 ms`** | `94.1%` |
| `PressureAware-Hysteresis-WidthCap` | `[PROMISING]` | **`4,835.6 tok/s`** | **`1.63x`** | **`0`** | **`0`** | `22.2` | **`22.9 ms`** | `93.7%` |
| `Static-FullTree-NoBudgetGuard` | `[NOT PROMISING]` | `3,821.7 tok/s` | `1.29x` | `124` | `124` | `32.0` | `79.6 ms` | `94.1%` |
| `Hard-Cutoff-SpecDisable-75pct` | `[NOT PROMISING]` | `2,960.0 tok/s` | `1.00x` | `0` | `0` | `1.0` | `16.2 ms` | `92.6%` |
| `NoSpec-AR-Baseline` | `[NOT PROMISING]` | `2,960.0 tok/s` | `1.00x` | `0` | `0` | `1.0` | `16.2 ms` | `92.6%` |

## Reproduction

```bash
python3 speculative-kv-tree-pruning-budget/verify.py
pytest -q speculative-kv-tree-pruning-budget/
/usr/bin/lean speculative-kv-tree-pruning-budget/proofs.lean
```
