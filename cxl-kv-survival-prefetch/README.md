# Coherent CXL 3.1 / NVLink-C2C KV Fabrics with Learned Survival Prefetch (`cxl-kv-survival-prefetch`)

Wave 16 / Loop 2 research lab addressing **Audit v2 Frontier #6** by extending `Lookahead-CN-Belady` + `TierGate-KV` (`kv-tiering-cxl-nvme`) to **1M+ context** with an online Weibull/exponential hazard survival estimator and a bandwidth-aware, tail-latency-gated C2C/CXL prefetch queue.

## Hardware Fabric Model

| Tier | Fabric / Media | Read BW | Write BW | Base Latency |
| :--- | :--- | ---: | ---: | ---: |
| Tier 0 | **NVLink-C2C** | 900 GB/s | 900 GB/s | 0.15 µs |
| Tier 1 | **CXL 3.1** | 128 GB/s | 128 GB/s | 0.35 µs |
| Tier 2 | **Gen5 NVMe** | 28 GB/s | 22 GB/s | 45.0 µs |

Closed-form control thresholds (2 MB KV blocks, tail SLO = `120.0 µs`, recompute = `480.0 µs`):
- Prefetch break-even probability (CXL → C2C): **`p*_prefetch = 0.5695`**
- NVMe write-back admission (`TierGate-KV`): **`p*_nvme = 0.5257`**

## Novel Algorithm: `SurvPrefetch-CXL`

1. **Online Weibull Hazard Estimator (`survival_model.py`):** Strictly causal $O(1)$ per-access Welford/EWMA gap calibration computing conditional reuse probability $P(T \le a + H \mid T > a) = 1 - \exp(-[(a+H)/\lambda]^k + [a/\lambda]^k)$ with CV moment-matched shape $k \in [0.35, 2.5]$.
2. **3-Stage Tail-Latency Gating (`policies.py`):**
   - *Gate 1 (Break-Even)*: Only prefetch blocks with $\hat{p} \ge p^*_{\text{prefetch}}$.
   - *Gate 2 (Queue Slack)*: Bound prefetch insertions by `slack_prefetch_budget_blocks("cxl", current_stall_us)`.
   - *Gate 3 (Empirical Precision Circuit-Breaker)*: Automatically throttles and enters cooldown when rolling prefetch precision drops below `0.90 * p*_prefetch` (e.g., adversarial noisy predictor).
3. **Admission-Filtered NVMe Write-Back:** Demotions to NVMe are gated at $\hat{p} \ge p^*_{\text{nvme}}$, eliminating wasted SSD endurance on streaming traffic.

## Headline Results (1M Context = 1,048,576 Tokens)

### Zipfian Skew (1M, seed=42)

| Policy | C2C% | CXL% | Mean (µs) | p99 (µs) | SLO% | NVMe (GB) | Prefetch Prec% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LRU` | 58.9 | 23.8 | 9.91 | 116.43 | 100.0 | 0.234 | 0.0 |
| `LFU` | 67.8 | 14.8 | 8.76 | 116.43 | 100.0 | 0.236 | 0.0 |
| `Lookahead-CN-Belady` | 65.2 | 17.2 | 7.52 | 18.37 | 100.0 | 0.000 | 7.0 |
| `Oracle-Belady-OPT` | 74.9 | 9.4 | 6.17 | 18.37 | 100.0 | 0.000 | 0.0 |
| **`SurvPrefetch-CXL`** | **65.3** | **17.6** | **7.50** | **18.37** | **100.0** | **0.000** | **28.6** |

Across the **128K → 1M** Zipf sweep, `SurvPrefetch-CXL` beats `LRU`, `LFU`, and `Lookahead-CN-Belady` on mean latency at every scale (128K: `5.38` vs `5.46 µs`; 256K: `5.94` vs `6.02 µs`; 512K: `6.36` vs `6.42 µs`; 1M: `7.50` vs `7.52 µs`) with **4.1× higher prefetch precision** at 1M (`28.6%` vs `7.0%`).

### Falsified Dead Ends (`[NOT PROMISING]`)

- **G1 — Ungated Prefetch under Adversarial Noise (`noise=0.80`):** p99 latency blows up **`43,643.72 µs`** vs **`18.37 µs`** gated (`2,376×`).
- **G2 — Unfiltered NVMe Write-Back on Zero-Reuse 1M Streaming:** writes **`2.880 GB`** for `0.0%` hits vs **`0.000 GB`** (`-100.0%`).
- **G3 — Static Fixed-Depth Prefetching (`d=8`) on 1M RAG Burst over CXL 3.1:** saturates queue, spiking p99 to **`134,283.42 µs` (`3.0%` SLO)** vs **`116.43 µs` (`100.0%` SLO)**.
- **G4 — Memoryless Exponential Hazard (`k=1`) on Heavy-Tailed 1M RAG Burst:** drops C2C hit rate `39.1%` → `33.2%` and raises mean latency `12.86` → `17.67 µs` (`+37.4%`).

## Formal Verification (`proofs.lean`)

8 pure Lean 4 `Init` theorems (`0 sorry`, `0 import Mathlib`, `0 custom axioms`):
1. `prefetch_breakeven_nonneg`
2. `prefetch_below_breakeven_regresses`
3. `write_amp_savings_bound`
4. `zero_reuse_optimal_admission`
5. `c2c_lt_cxl_latency_dominance`
6. `cxl_lt_nvme_latency_dominance`
7. `survival_gated_tail_slo_feasible`
8. `slack_overflow_violates_slo`

## Reproduction Commands

```bash
python3 cxl-kv-survival-prefetch/verify.py
python3 -m pytest cxl-kv-survival-prefetch/
$HOME/.elan/bin/lean cxl-kv-survival-prefetch/proofs.lean
```
