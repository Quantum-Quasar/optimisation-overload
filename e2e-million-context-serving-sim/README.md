# End-to-End 1M-Context Disaggregated LLM Serving Simulator (`MillionCtx-DisaggSim`)

Composes **Ring/Context-Parallel (CP) prefill**, **Paged INT2-KV decode** (`7.55x` net KV compression), **LRU prefix-cache retention**, **disaggregated prefill/decode GPU pool optimization** ($N_P + N_D = 64$ H100-80GB GPUs), and **speculative draft-tree decoding** ($\gamma = 4, \alpha = 0.78 \implies E[\tau] = 3.24$ tokens/verify) into a unified TTFT, TPOT, SLO-attainment, and goodput optimizer for 32K–1M token contexts (Llama-3-70B-class GQA, `output_tokens=1024`, TPOT SLO = `50 ms`).

## Verified Benchmark Metrics (`seed=42`, 64× H100-80GB Cluster)

| Context | System | P/D Split (`CP`) | KV / Seq | TTFT (SLO) | TPOT (SLO) | SLO Att. | Goodput (req/s) |
| :--- | :--- | :---: | ---: | :---: | :---: | ---: | ---: |
| **32K** | Colocated BF16 Naive | `64/0` (`4`) | `10.7 GB` | `3.69s` (`2.5s`) | `678.8 ms` (`50ms`) | `0.0%` | `0.000` |
| **32K** | Disagg BF16 Static | `32/32` (`8`) | `10.7 GB` | `1.76s` (`2.5s`) | `14.7 ms` (`50ms`) | `99.7%` | `2.680` |
| **32K** | Colocated Chunked INT2 | `64/0` (`8`) | `1.4 GB` | `0.83s` (`2.5s`) | `63.3 ms` (`50ms`) | `23.5%` | `0.385` |
| **32K** | **`MillionCtx-DisaggOpt`** | **`48/16` (`8`)** | **`1.4 GB`** | **`0.85s` (`2.5s`)** | **`3.3 ms` (`50ms`)** | **`100.0%`** | **`7.221`** |
| **128K** | Disagg BF16 Static | `32/32` (`8`) | `42.9 GB` | `11.21s` (`8.0s`) | `20.8 ms` (`50ms`) | `1.1%` | `0.004` |
| **128K** | Colocated Chunked INT2 | `64/0` (`8`) | `5.7 GB` | `6.47s` (`8.0s`) | `88.8 ms` (`50ms`) | `1.7%` | `0.011` |
| **128K** | **`MillionCtx-DisaggOpt`** | **`56/8` (`8`)** | **`5.7 GB`** | **`6.54s` (`8.0s`)** | **`4.3 ms` (`50ms`)** | **`94.4%`** | **`1.022`** |
| **512K** | Disagg BF16 Static | `32/32` (`24`) | `171.8 GB` | `40.30s` (`35.0s`) | `14.7 ms` (`50ms`) | `19.1%` | `0.007` |
| **512K** | Colocated Chunked INT2 | `64/0` (`8`) | `22.8 GB` | `76.14s` (`35.0s`) | `190.4 ms` (`50ms`) | `0.0%` | `0.000` |
| **512K** | **`MillionCtx-DisaggOpt`** | **`56/8` (`24`)** | **`22.8 GB`** | **`25.76s` (`35.0s`)** | **`8.3 ms` (`50ms`)** | **`99.0%`** | **`0.091`** |
| **1M** | Colocated / Disagg BF16 | `64/0` / `32/32` | `343.6 GB` | **OOM** | **OOM** | `0.0%` | `0.000` |
| **1M** | Colocated Chunked INT2 | `64/0` (`8`) | `45.5 GB` | `292.02s` (`85.0s`) | `311.0 ms` (`50ms`) | `0.0%` | `0.000` |
| **1M** | **`MillionCtx-DisaggOpt`** | **`56/8` (`40`)** | **`45.5 GB`** | **`59.44s` (`85.0s`)** | **`8.95 ms` (`50ms`)** | **`99.7%`** | **`0.024`** |

**Key Findings:**
- **Optimal P/D Pool Shift:** As context scales from `32K` to `1M`, optimal prefill allocation shifts from `48P/16D` (`75%` prefill) to `56P/8D` (`87.5%` prefill, `CP=40`), because quadratic $O(L^2)$ prefill dominates compute while INT2-KV + speculative decoding keep 1M decode TPOT at `8.95 ms` on a single 8-GPU decode node.
- **Goodput Multipliers:** `MillionCtx-DisaggOpt` delivers **2.69x** higher goodput at `32K`, **92.9x** at `128K`, **13.0x** at `512K`, and is the **only** architecture achieving positive SLO-compliant goodput (`99.7%` SLO, `0.024 rps`) at `1M` tokens.

## Lean 4 Formal Theorem Inventory (`proofs.lean`)
9 pure Lean 4 `Init` theorems (zero `Mathlib`, zero `sorry`, zero custom axioms):
1. `gpu_pool_conservation`: Exact cluster GPU & HBM conservation $(N_P + N_D) M = N_{\text{tot}} M$.
2. `int2_kv_compression_bound`: Exact `8x` INT2-KV vs BF16-KV compression identity.
3. `int2_kv_1m_hbm_feasibility`: Concrete 1M-token 70B-GQA HBM feasibility (`40,960 MB < 320,000 MB < 327,680 MB`).
4. `ring_cp_prefill_compute_scaling`: Strict per-rank prefill work reduction $\lceil W / P_{\text{CP}} \rceil < W$ for $W, P_{\text{CP}} \ge 2$.
5. `ring_cp_overlap_hiding_bound`: Strict compute-communication overlap $\max(t_{\text{comp}}, t_{\text{comm}}) < t_{\text{comp}} + t_{\text{comm}}$.
6. `prefix_cache_quadratic_attention_savings`: Strict quadratic attention reduction $L^2 - L_{\text{hit}}^2 < L^2$ for $L_{\text{hit}} > 0$.
7. `speculative_tree_tpot_amortization`: Strict amortized TPOT reduction $\lceil t_{\text{step}} / k_{\text{acc}} \rceil < t_{\text{step}}$ for $t_{\text{step}}, k_{\text{acc}} \ge 2$.
8. `disaggregated_bottleneck_goodput_bound`: Pipeline bottleneck throughput $\min(G_P, G_D) = G_P \le G_D$ when $G_P \le G_D$.
9. `slo_goodput_pareto_dominance`: Cross-multiplied SLO-compliant goodput dominance $s_B q_B < s_A q_A$.

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean e2e-million-context-serving-sim/proofs.lean
PYTHONDONTWRITEBYTECODE=1 python3 e2e-million-context-serving-sim/verify.py
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q -o cache_dir=/tmp/pytest_cache e2e-million-context-serving-sim/
```
