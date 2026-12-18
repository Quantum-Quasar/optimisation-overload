# 3-Tier KV-Cache Hierarchy (`kv-tiering-cxl-nvme/`, Audit Sec 4.2)

Deterministic discrete-event simulator, novel serving-control algorithms, adversarial falsification suite, and machine-checked Lean 4.36.0 proofs for 3-tier KV-cache hierarchies (**HBM3e $\to$ Host DRAM / CXL 3.0 / NVLink-C2C $\to$ Gen5 NVMe SSD**) on long-context (32K–256K) Llama-3-70B-FP8 inference.

## Problem & Calibrated Hardware Profiles

Long-context multi-turn and RAG serving overflows GPU HBM3e KV budgets (`32–96 GB`). Naive reactive tiering suffers from uniform-cost LRU eviction, synchronous NVMe stalls, 4 KB IOPS walls, and uncontrolled SSD write amplification. We calibrate three hardware stacks:

| Profile | Tier 0 (HBM3e) | Tier 1 (Host DRAM / CXL / C2C) | Tier 2 (Gen5 NVMe) |
| :--- | :--- | :--- | :--- |
| `h100_pcie5` | 3.35 TB/s, 0.10 µs | PCIe Gen5: 64 GB/s, 1.20 µs | 1× Gen5 NVMe: 14 GB/s R / 11 GB/s W, 55 µs |
| `h100_cxl3` | 3.35 TB/s, 0.10 µs | CXL 3.0: 128 GB/s, 0.40 µs | 4× RAID-0 Gen5: 56 GB/s R / 44 GB/s W, 45 µs |
| `b200_c2c` | 8.00 TB/s, 0.08 µs | NVLink-C2C: 450 GB/s, 0.20 µs | 4× RAID-0 Gen5: 56 GB/s R / 44 GB/s W, 45 µs |

## Novel Algorithms

1. **`Lookahead-CN-Belady`** (`policies.py`): Combines bounded asynchronous layer-$(l+\delta^*)$ prefetching at exact optimal depth $\delta^* = \lceil T_{\text{fetch}}(P) / T_{\text{layer}} \rceil$ with cost-normalized eviction scoring $v(p) = \widehat{\text{ReuseProb}}(p) \cdot C_{\text{miss}}(\text{tier}(p)) / \text{Size}(p)$ using strictly causal online prefix/session telemetry.
2. **`TierGate-KV`** (`policies.py`): Admission-filtered dual-tier write-back admitting DRAM evictions to NVMe if and only if $\widehat{\text{ReuseProb}}(p) \ge p_{\text{reuse}}^* = (T_{\text{write}} + T_{\text{read}}) / T_{\text{recompute}}$ and $T_{\text{read}} < T_{\text{recompute}}$, paired with dynamic fetch-vs-recompute routing on Tier 2 hits.

## Headline Quantitative Results

### Multi-Turn Zipfian Prefix-Reuse (32K–128K, seed=42, H100 + CXL 3.0 + 4× RAID-0 NVMe)

| Policy | Mean TTFT (ms) | p99 ITL (ms) | ITL SLO ($\le 50$ ms) | HBM Hit | NVMe Written (GB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Reactive-LRU` | 967.22 | 26.17 | 100.0% | 17.0% | 202.33 |
| `Belady-MIN-Oracle` | 944.98 | 24.84 | 100.0% | 31.3% | 124.32 |
| `Prefix-Depth-LFU-LRU` | 951.60 | 24.84 | 100.0% | 30.7% | 159.05 |
| **`Lookahead-CN-Belady`** | **934.72** | 25.40 | 100.0% | 24.7% | 150.49 |
| **`Lookahead-CN-Belady + TierGate-KV`** | **957.42** | **23.74** | **100.0%** | 24.7% | **52.34 (-74.1%)** |

On **B200 + NVLink-C2C + 4× RAID-0 NVMe**, `Lookahead-CN-Belady` lowers mean TTFT from `416.67` $\to$ `390.81 ms` (`-6.21%`, beating Belady-MIN-Oracle `394.73 ms`), and `+TierGate-KV` cuts p99 ITL `13.31` $\to$ `10.78 ms` (`-19.01%`) and NVMe writes `202.33` $\to$ `49.83 GB` (`-75.4%`). On **64K–256K RAG** (`H100 + PCIe5 + 1× NVMe`, seed=101), `Lookahead-CN-Belady + TierGate-KV` cuts p99 ITL `34.40` $\to$ `23.14 ms` (`-32.7%`) and NVMe writes `170.62` $\to$ `4.19 GB` (`-97.5%`).

### Falsified Dead Ends

- **Sync Blocking NVMe Decode:** Blows up p99 ITL to `253.11 ms` (`10.66×` over Lookahead+TierGate, `0.0%` 50 ms SLO attainment) on PCIe5/1× NVMe and `116.08 ms` on 4× RAID-0.
- **Unfiltered NVMe Write-Back on Zero-Reuse Single-Turn Traffic:** Burns `187.23 GB` of NVMe writes for `0` hits (`0.0%` benefit); `TierGate-KV` writes `0.00 GB` (`-100.0%`).
- **4 KB Small-Page NVMe Reads (IOPS Wall):** Collapses effective SSD bandwidth `11.39×` on 4× RAID-0 (`56.0` $\to$ `4.92 GB/s`) and `5.91×` on 1× Gen5 NVMe (`14.0` $\to$ `2.37 GB/s`), inflating RAG TTFT `+36.4%` (`2107.30` $\to$ `2873.73 ms`).
- **Over-Aggressive Unbounded Prefetching ($\delta=18, \eta=0.25$):** Collapses HBM hit rate `24.7%` $\to$ `0.0%`, regresses TTFT past Reactive-LRU (`970.64` vs `967.22 ms`), and spikes p99 ITL `2.61×` to `62.01 ms` (50 ms SLO violation).

## Reproduction & Verification

```bash
python3 kv-tiering-cxl-nvme/verify.py
pytest kv-tiering-cxl-nvme/
lean kv-tiering-cxl-nvme/proofs.lean
```
