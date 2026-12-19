# `heterogeneous-gpu-pipeline-sched` (`HetPipe-DP`)

Mixed-generation GPU cluster training (**B200 + H100 + A100**) for 1F1B pipeline parallelism: solving **non-uniform layer-to-stage partitioning**, **HBM-constrained activation budgeting**, **inter-generation NVLink/InfiniBand bottleneck alignment**, and **adaptive microbatch scheduling**.

## Problem Statement

Production training clusters frequently combine multiple GPU generations (`B200-192GB`, `H100-80GB`, `A100-80GB`, `A100-40GB`) with up to `7.21×` sustained dense BF16 compute spread (`1125` vs. `495` vs. `156` TFLOPS @ 50% MFU), `4.8×` HBM spread (`192` vs. `80` vs. `40` GiB), and asymmetric intra-node NVLink vs. cross-generation InfiniBand links. Standard pipeline partitioners break down in three distinct ways:
1. **Uniform partitioning** is straggler-bound by the slowest `A100` stage, leaving `B200`/`H100` GPUs idle most of each microbatch cycle.
2. **Homogeneous-only fallback** avoids stragglers by idling entire older GPU tiers, wasting `35%+` of cluster compute and aggregate HBM.
3. **Greedy TFLOPS-proportional partitioning** ignores 1F1B in-flight activation asymmetry ($\min(M, P - s)$ microbatches held on stage $s$) and per-tier HBM ceilings, crashing with OOM on long-context workloads or small-HBM early stages.

## Novel Method: `HetPipe-DP`

`HetPipe-DP` (`scheduler.py:hetpipe_dp_partition`, `scheduler.py:hetpipe_dp_adaptive`) solves the exact constrained makespan minimization problem:
$$\min_{\pi,\, \{l_s, c_s\}_{s=0}^{P-1}} \;\sum_{s=0}^{P-1} T_s(l_s, c_s) + (M - 1)\max_{0 \le s < P} T_s(l_s, c_s)$$
subject to exact layer conservation $\sum_{s=0}^{P-1} l_s = L$ ($l_s \ge 1$) and per-stage 1F1B HBM feasibility:
$$M_{\text{peak}}(s, l_s, c_s) = M_{\text{param}}(s, l_s) + \min(M, P - s) \cdot l_s \cdot m_{\text{act}}(c_s) + M_{\text{comm}} \le \text{HBM}_{\text{usable}}(\text{tier}_s).$$

- **Exact Parametric DP:** Because $\max_s T_s$ comes from the finite set of feasible stage latencies $\mathcal{C} = \{T_s(l, c)\}$, `HetPipe-DP` sweeps candidate bottleneck caps $\tau \in \mathcal{C}$ (with exact lower-bound pruning) and runs bottom-up DP minimizing $\sum_s T_s(l_s, c_s)$ subject to $T_s \le \tau$ and HBM feasibility, jointly selecting per-stage activation checkpointing $c_s \in \{\text{none}, \text{selective}, \text{full}\}$.
- **Contiguous Tier-Block Ordering:** Evaluates all $k! \le 6$ contiguous tier-block permutations (keeping same-generation GPUs adjacent to minimize cross-generation IB cuts while balancing layer count $\times$ in-flight microbatch activation pressure).
- **Adaptive Microbatch Scheduling:** Jointly searches $(M, b)$ factorizations for fixed global batch size $B_{\text{global}} = M \cdot b$ to minimize exact discrete-event 1F1B simulated makespan.

## Headline Quantitative Results

### 1. Primary 8-Stage Mixed Cluster (`2×B200 + 3×H100 + 3×A100_80GB`, Llama-70B, `L=80, TP=4, seq=4096, B=32`)

| Method | Layers per Stage | `(M, b)` | Feasible? | Peak HBM | 1F1B Makespan (ms) | Throughput (tok/s) | Speedup vs. Uniform |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `uniform` | `[10, 10, 10, 10, 10, 10, 10, 10]` | `(16, 2)` | Yes | `95.3%` | `16,126.36` | `8,127.8` | `1.00×` |
| `homogeneous_fallback` (`2×B200`) | `[40, 40]` (6 GPUs idle) | `(16, 2)` | Yes | `93.9%` | `8,949.73` | `14,645.4` | `1.80×` |
| `greedy_throughput` | `[20, 20, 10, 9, 9, 4, 4, 4]` | `(16, 2)` | Yes | `95.3%` | `7,452.99` | `17,586.5` | `2.16×` |
| **`hetpipe_dp`** | `[21, 23, 10, 10, 10, 1, 3, 2]` | `(16, 2)` | **Yes** | `97.0%` | **`5,511.93`** | **`23,779.7`** | **`2.93×`** |
| **`hetpipe_dp_adaptive`** | `[23, 23, 10, 10, 10, 1, 1, 2]` | `(32, 1)` | **Yes** | `78.1%` | **`4,809.24`** | **`27,254.2`** | **`3.35×`** |

### 2. Long-Context Tight-HBM 6-Stage Cluster (`2×B200 + 2×H100 + 2×A100_40GB`, Llama-32B, `L=64, TP=2, seq=8192, M=16, b=2`)

| Method | Feasible? | OOM Stages | Peak HBM | 1F1B Makespan (ms) | Throughput (tok/s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `uniform` | **No (OOM)** | `[2, 3, 4, 5]` | `199.7%` | — | `0.0` |
| `greedy_throughput` | **No (OOM)** | `[0, 1, 2, 3]` | `149.8%` | — | `0.0` |
| `homogeneous_fallback` (`2×B200`) | Yes | `[]` | `96.1%` | `17,365.17` | `15,096.0` |
| **`hetpipe_dp`** | **Yes** | **`[]`** | **`97.8%`** | **`12,390.86`** | **`21,156.2` (`1.40×` vs. homo)** |

### 3. Exact Optimality & Formal Verification
- **DP vs. Exhaustive Brute-Force Parity:** `8/8` heterogeneous test instances match to `0.00e+00` ms (`<1e-11` ms tolerance).
- **Machine-Checked Lean 4 Proofs (`proofs.lean`):** 9 pure Lean 4 `Init` theorems (`0` `sorry`, `0` `import Mathlib`, `0` custom axioms) proving steady-state bottleneck = max stage latency, exact bubble fraction $(P-1)/(M+P-1)$, layer conservation, strict throughput dominance of balanced heterogeneous partitioning over uniform partitioning, and 1F1B early-stage activation asymmetry.

## Reproduction Commands

```bash
# 1. Machine-check pure Lean 4 proofs
$HOME/.elan/bin/lean heterogeneous-gpu-pipeline-sched/proofs.lean

# 2. Run full deterministic verification suite (<20s CPU)
python3 heterogeneous-gpu-pipeline-sched/verify.py

# 3. Run unit & parity test suite
python3 -m pytest heterogeneous-gpu-pipeline-sched/
```
