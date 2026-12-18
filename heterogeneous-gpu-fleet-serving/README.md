# Heterogeneous GPU Fleet Serving (`heterogeneous-gpu-fleet-serving/`)

Investigating **mixing heterogeneous GPU tiers (B200 + H100 + depreciated A100 / L40S)** in disaggregated Prefill-Decode (PD) and Pipeline-Parallel (PP) LLM serving pools to maximize SLO-feasible goodput-per-dollar (`tok/s/$`) while meeting strict TTFT & TPOT SLOs.

---

## 1. Problem Statement & Core Insight

Production inference fleets are rarely homogeneous: operators hold depreciated A100-80GB and L40S-48GB clusters alongside H100-SXM5 and frontier B200-SXM nodes. Naive strategies fail in opposite directions:
- **Homogeneous-only pools** leave depreciated tiers idle and overpay on frontier GPUs for memory-bandwidth-bound decode.
- **Naive heterogeneous mixing** (uniform PP layer splits, round-robin routing, placing 64K prefill on L40S, or link-oblivious KV transfers over 100G Eth) triggers `2×–10×` straggler and tail-latency collapses.

By exploiting **Ricardo comparative advantage**—frontier B200/H100 for compute-bound long-context Prefill (`2,475 / 1,088` eff. TFLOPS) and depreciated A100 (`TP=4`, `895 tok/s/$`) for memory-BW-bound Decode—paired with exact non-uniform PP partitioning (`HeteroPP-DP`) and KV-link-aware routing (`KVFlow-Router`), heterogeneous fleets slash `$/1M tokens` by **26.6%–34.3%** at **100.0% Joint SLO**.

---

## 2. Novel Algorithms Implemented

1. **`HeteroPP-DP` (`algorithms.py`)**: Globally optimal discrete minimax non-uniform pipeline-parallel layer partitioner across heterogeneous GPU chains, solving $\min_{\sum l_k = L} \max_k (l_k c_k + \tau_k^{\text{comm}})$ subject to VRAM layer limits $1 \le l_k \le M_k^{\max}$ in $O(K \log(L \max c_k))$ via monotone parametric binary search + local swap polish (`0.0 ms` gap vs exhaustive integer search).
2. **`HeteroPD-MILP-Flow` + `KVFlow-Router` (`algorithms.py`)**: Exact Mixed-Integer Linear Program (`scipy.optimize.milp`, `mip_rel_gap=0.0`) jointly optimizing per-tier Prefill/Decode replica counts and cross-tier KV-bandwidth-constrained request flows, paired with an online SLO-, load-, and NIC-queue-aware request router supporting layer-wise pipelined KV overlap.

---

## 3. Headline Quantitative Results (Llama-3.1-70B-FP8, `seed=42`)

### Experiment 1: Non-Uniform vs. Uniform Pipeline Parallelism (`L=80`, `B=16`, `4K ctx`)
| Pipeline Chain | Method | Layer Split | Bottleneck (ms) | Throughput (tok/s) | Fast-GPU Idle | Speedup |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| `B200 + H100 + L40S` | Uniform-PP (D1) | `(27, 27, 26)` | `40.893` | `391.3` | `88.2%` | `1.00×` |
| `B200 + H100 + L40S` | **HeteroPP-DP** | **`(53, 22, 5)`** | **`9.187`** | **`1,741.5`** | **`10.9%`** | **`4.45×`** |
| `B200 + H100 + A100` | Uniform-PP (D1) | `(27, 27, 26)` | `17.525` | `913.0` | `72.5%` | `1.00×` |
| `B200 + H100 + A100` | **HeteroPP-DP** | **`(48, 20, 12)`** | **`8.362`** | **`1,913.4`** | **`0.9%`** | **`2.10×`** |

### Experiment 2 & 3: Mixed Production Traffic (`Short Chat + 4K Reasoning + 64K RAG`, 60s Trace)
| Fleet / Policy | Joint SLO | TTFT p99 (ms) | TPOT p99 (ms) | Goodput (tok/s) | Cost (`$/1M tok`) | Goodput/$ (`tok/s/$`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **HeteroPD-MILP-Flow + KVFlow-Router** | **100.0%** | **1,806.3** | **26.5** | **8,670.1** | **`$1.599`** | **`173.7`** |
| Homogeneous H100-Only PD | 100.0% | 1,509.2 | 25.3 | 8,670.1 | `$2.435` (`+52.3%`) | `114.1` |
| Homogeneous B200-Only PD | 100.0% | 1,265.8 | 19.0 | 8,670.1 | `$2.179` (`+36.3%`) | `127.5` |

### Falsified Dead Ends (`D1–D4`)
| Dead End | Failure Mode | Quantitative Collapse |
| :--- | :--- | :--- |
| **D1: Uniform-PP (`B200+H100+L40S`)** | Slowest stage straggler | `4.45×` lower throughput (`391.3` vs `1,741.5 tok/s`), `88.2%` B200 idle |
| **D2: 64K Prefill on L40S** | Low-FLOPS TTFT blowup | `0.0%` SLO (`31,731.6 ms` TTFT p99) vs `100.0%` SLO (`7,021.4 ms`) on B200 |
| **D3: Naive Round-Robin (Hetero Pool)** | Slow-tier queue instability | `10.65×` TTFT p99 inflation (`1,692.7 -> 18,022.8 ms`), SLO `100% -> 81.4%` |
| **D4: Link-Oblivious Blocking 100G Eth KV** | NIC serialization wall | SLO collapses `81.1% -> 37.1%`, TTFT p99 `2.46×` worse, goodput `2.17×` lower |

---

## 4. Reproduction & Verification

```bash
# 1. Machine-check all 8 Lean 4.36.0 core theorems (0 sorry, 0 custom axioms)
/usr/bin/lean heterogeneous-gpu-fleet-serving/proofs.lean

# 2. Run deterministic end-to-end verification contract (<15s, exits 0 on PASS)
python3 heterogeneous-gpu-fleet-serving/verify.py

# 3. Run unit & parity test suite
pytest -q heterogeneous-gpu-fleet-serving/

# 4. Print full benchmark tables
python3 heterogeneous-gpu-fleet-serving/benchmarks.py
```
