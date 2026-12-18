# Unified 10M+ Context Hierarchical Memory Fabric (`ten-million-ctx-memory-fabric/`)

**Wave 25 (2028+ Frontier #4): HBM4-PIM $\times$ CXL 3.1 $\times$ ZNS NVMe Zero-Copy Co-Design**

At **10M tokens**, KV cache per single request reaches **0.70 TB** (`DeepSeek-671B-MoE-MLA`) to **3.28 TB** (`Llama-3-70B-GQA8`). No single memory tier suffices: HBM4-only requires **18 Rubin GPUs** per 70B request (`>16` GPUs OOM wall), CXL 3.1 alone takes **4.2–25.3 seconds per token**, and naive HBM+NVMe suffers **>400 ms p99 ITL** and **WAF = 3.55**.

This lab unifies four prior single-tier labs (`memory-centric-pim-hbm4-sim/`, `cxl3-learned-kv-fabric/`, `nvme-zns-cxl-checkpoint-tiering/`, `sparse-kv-paged-attention-v4/`) into one coherent 4-tier fabric via two novel algorithms:

1. **`OmniTier-10M-Fabric`**: Co-designs (a) **HBM4-PIM** bank-local INT8 Quest min/max sketch filtering (`10.98–25.60 GB` resident in HBM4, `64 TB/s`/GPU thermally-gated scan, `>600x` CXL traffic reduction), (b) **CXL 3.1 `RO-BuddySlab`** immutable 64-token shared prefix superpages (`BI = 0.00 GB`, `rho <= 0.72` queueing guardrail), and (c) **Gen5 ZNS `ZoneSeg-ColdKV`** + `CXL-CoalesceRing` (`256 KB` aligned sequential appends, `open_zones <= 14`, exact `WAF = 1.0000`).
2. **`HysteresisGate-4T`**: Dual-threshold reuse hysteresis (`tau_HBM = 2.6`, `tau_C2C = 1.7`), minimum dwell cooldown (`D_min = 8` steps), and **Direct-Bypass** zero-eviction cold streaming that eliminates cross-tier promotion/demotion ping-pong storms.

---

## Headline Quantitative Results (10M Tokens, Deterministic Seeds 42 / 101 / 202)

### DeepSeek-671B-MoE-MLA (`0.70 TB` KV/req, 1-GPU Rubin-HBM4-PIM Slice)

| Pathway | GPUs | RepoAgent p99 ov | AdvDrift p99 ov | Sub-ms % | p99 CXL $\rho$ | WAF | BI (GB) | Mig Amp | \$/1M tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OmniTier-10M + HysteresisGate-4T`** | **1** | **0.316 ms** | **0.810 ms** | **100.0%** | **0.023–0.079** | **1.000** | **0.00** | **1.31–1.37x** | **\$5.42–\$5.65** |
| `OmniTier-NoHysteresis` (Ablation) | 1 | 0.464 ms | 1.638 ms | 0.7–100% | 0.069–0.254 | 1.000 | 0.00 | 3.67–3.74x | \$5.48–\$6.09 |
| `HBM-Only-10M` (Dead End 1) | 4 | 0.000 ms | 0.000 ms | 100.0% | 0.000 | 1.000 | 0.00 | 1.00x | \$12.99 |
| `Naive-2Tier-HBM-ConvNVMe` (Dead End 2) | 1 | 93.36 ms | 247.96 ms | 0.0% | — | 3.550 | 0.00 | 3.00x | \$38.48–\$130.57 |
| `Uncoordinated-4Tier-LRU` (Dead End 3) | 1 | 9.321 ms | 16.742 ms | 0.0–19.3% | 0.070–0.260 | 1.000 | 0.17–0.97 | 3.67–3.74x | \$9.71–\$13.95 |
| `Full-10M-CXL-NoPIM` (Dead End 4) | 1 | 4,189.5 ms | 4,189.5 ms | 0.0% | 0.995 | 1.000 | 0.00 | 1.00x | \$2,596.00 |

### Llama-3-70B-GQA8 (`3.28 TB` KV/req, 2-GPU Slice vs 18-GPU HBM-Only)

| Pathway | GPUs | RepoAgent p99 ov | EntRAG p99 ov | AdvDrift p99 ov | WAF | BI (GB) | Mig Amp | \$/1M tok |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OmniTier-10M + HysteresisGate-4T`** | **2** | **0.726 ms** | **0.669 ms** | **2.474 ms** | **1.000** | **0.00** | **1.31–1.37x** | **\$5.86–\$7.47** |
| `OmniTier-NoHysteresis` (Ablation) | 2 | 2.361 ms | 2.518 ms | 167.039 ms | 1.000 | 0.00 | 4.45–4.59x | \$6.28–\$112.13 |
| `HBM-Only-10M` (Dead End 1) | **18 (OOM $\le 16$)** | 0.000 ms | 0.000 ms | 0.000 ms | 1.000 | 0.00 | 1.00x | \$35.75 |
| `Naive-2Tier-HBM-ConvNVMe` (Dead End 2) | 2 | 384.06 ms | **552.07 ms** | **1,172.41 ms** | **3.550** | 0.00 | 3.00x | \$174.37–\$860.68 |
| `Uncoordinated-4Tier-LRU` (Dead End 3) | 2 | 16.659 ms | 16.541 ms | **503.153 ms** | **2.750** | **1.07–5.75** | **4.45–4.59x** | \$20.00–\$392.87 |
| `Full-10M-CXL-NoPIM` (Dead End 4) | 2 | **11,865.0 ms** | **11,865.0 ms** | **11,865.0 ms** | 1.000 | 0.00 | 1.00x | \$12,148.49 |

- **Exactness & Formal Verification:** `0` PIM sketch upper-bound admissibility violations (under $\pm 12\sigma$ needle outliers), `1.665e-16` FP64 sparse-gather parity (`< 1e-13`), `0` 4-tier capacity/disjointness/byte-conservation violations, and **10 core theorems + 1 numeric witness** machine-checked in pure **Lean 4.36.0 core** (`proofs.lean`, `0 sorry`, `0` custom axioms).

---

## Reproduction Commands

```bash
/usr/bin/lean ten-million-ctx-memory-fabric/proofs.lean
python3 ten-million-ctx-memory-fabric/verify.py
python3 ten-million-ctx-memory-fabric/benchmark.py
pytest -q ten-million-ctx-memory-fabric/
```
