# `fp4-nvlink5-moe-alltoall/` — FP4/NVFP4 + NVLink-5 Multicast/SHARP MoE All-to-All

**Wave 17 (Extension Loop 3/5 — 2027+ Silicon & Fabrics)**

## Problem Statement

Prior labs (`moe-ep-alltoall-overlap/`, `quantized-comm-collectives/`) established that asymmetric quantization (`Asym-Q-A2A-Outlier`) cuts MoE All-to-All traffic `2.54×` on Hopper/NDR-IB. However, **Blackwell GB200 NVL72** (`1.8 TB/s` bidirectional / `900 GB/s` unidirectional NVLink-5 across a 72-GPU domain, hardware NVLS multicast & in-network SHARP reduction, hardware NVFP4 E2M1 + UE4M3 microscaling, and `800G` XDR IB cross-rack links) fundamentally shifts the crossover boundaries:

1. **Higher NVLink-5 Bandwidth Raises $M^*_{\text{NVL5}}$:** On `792 GB/s` effective NVLink-5, a standalone software Hadamard+NVFP4 kernel (`11.5 µs`) pushes the latency crossover to **$M^*_{\text{sw,NVL5}} = 12.67\text{ MB}$**, causing severe slowdowns on tiny $B \le 4$ decode packets (`0.115–0.459 MB`). Hardware-fused TMA epilogue quantization (`0.9 µs`) lowers the crossover `12.78×` to **$M^*_{\text{fused,NVL5}} = 0.992\text{ MB}$**, and an adaptive gate keeps $B \le 4$ regression-free.
2. **Asymmetric Combine Precision Remains Mandatory:** Unrotated FP4/NVFP4 on unnormalized post-SwiGLU weighted sums collapses BulkSNR under $\pm 12\sigma$ massive-activation outlier channels; combining Block-32 FWHT + NVFP4 Dispatch with NVLS-SHARP `FP8-E4M3 + 1.5% BF16` Outlier-Bypass Combine achieves `2.49×` traffic reduction while preserving `32.35 dB` Combine BulkSNR (`+21.61 dB` over naive FP4).
3. **9:1 NVLink-5 / 800G IB Asymmetry Creates a Cross-Rack Cliff at `EP > 72`:** Flat All-to-All across NVL72 rack boundaries (`EP=144, 256`) duplicates tokens across `100 GB/s` IB and exposes per-GPU Zipfian ($s=1.2$) stragglers directly to IB.
4. **NVLS Multicast Must Be Density-Gated:** Un-gated multicast on sparse top-2 routing wastes `75.0%` of NVLink-5 receive bandwidth on `G=8` groups.

---

## Novel Algorithms

1. **`NVL72-FusedHad-A2A`**: Hardware-fused orthonormal Block-32 FWHT + NVFP4 (`0.5625 B/elem`) Dispatch gated by $M^*_{\text{fused,NVL5}} = 0.992\text{ MB}$ + NVLS-SHARP Hybrid Combine (`98.5%` block-32 FP8-E4M3 + `1.5%` BF16 outlier bypass, `1.0458 B/elem`) + density-gated NVLS multicast (enabled only when local-rack fanout $\ge 4$).
2. **`RailAlign-NVL72-HierA2A`**: Multi-rack composition for `EP > 72` adding (a) rail-aligned single-copy NVFP4-Had token deduplication across 800G IB + `900 GB/s` intra-rack NVLink-5 fanout, and (b) exact associative intra-rack NVLS-SHARP pre-combine (`4.44e-16` FP64 parity) before returning 1 hybrid partial sum per active remote rack over IB.

---

## Headline Empirical Results

### 1. End-to-End & Combine-Only Numerical SNR ($\pm 12\sigma$ Post-SwiGLU Outliers, Top-8)

| Scheme | B/elem | Traffic Cut | E2E Overall | E2E BulkSNR | Combine BulkSNR | Rel-L2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BF16+BF16` (Baseline) | `4.0000` | `1.00×` | `51.09 dB` | `50.58 dB` | `55.62 dB` | `0.0028` |
| `Naive-FP4-Sym-Combine` (**Dead End D1**, blk64) | `1.0312` | `3.88×` | `13.25 dB` | `9.64 dB` | `10.74 dB` | `0.2174` |
| `Naive-NVFP4-Sym-Combine` (blk16 unrotated) | `1.1250` | `3.56×` | `15.73 dB` | `13.24 dB` | `15.67 dB` | `0.1636` |
| `Reversed-Asym` (`BF16-Disp + FP4-blk64-Comb`) | `2.5156` | `1.59×` | `15.90 dB` | `10.73 dB` | `10.74 dB` | `0.1603` |
| **`NVL72-FusedHad-A2A` (Novel)** | **`1.6083`** | **`2.49×`** | **`17.48 dB`** | **`17.14 dB`** | **`32.35 dB`** | **`0.1337`** |
| `NVFP4-Had + BF16-Combine` | `2.5625` | `1.56×` | `17.52 dB` | `17.26 dB` | `55.62 dB` | `0.1331` |

### 2. EP Scaling Across Single-Rack NVL72 & Multi-Rack 800G IB (`B=256`, Top-8, Zipf $s=1.2$)

| EP | Racks | Dedup | `Flat-BF16` | `Flat-NVFP4` (D3) | `NVL72-FusedHad` | `RailAlign-Hier` | Speedup vs BF16 | Speedup vs FlatFP4 | IB Cut |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `8` | `1` | `1.00×` | `188.61 µs` | `78.57 µs` | **`61.41 µs`** | **`61.41 µs`** | **`3.07×`** | `1.28×` | `1.00×` |
| `32` | `1` | `1.00×` | `624.81 µs` | `253.95 µs` | **`195.66 µs`** | **`195.66 µs`** | **`3.19×`** | `1.30×` | `1.00×` |
| `72` | `1` | `1.00×` | `1369.74 µs` | `553.47 µs` | **`424.93 µs`** | **`424.93 µs`** | **`3.22×`** | `1.30×` | `1.00×` |
| `144` | `2` | `3.90×` | `12335.18 µs` | `4965.89 µs` | `4965.89 µs` | **`847.26 µs`** | **`14.56×`** | **`5.86×`** | **`3.90×`** |
| `256` | `4` | `2.14×` | `33846.50 µs` | `13614.95 µs` | `13614.95 µs` | **`1510.65 µs`** | **`22.41×`** | **`9.01×`** | **`2.14×`** |

### 3. Falsified Dead Ends

- **D1 (`Naive-FP4-Sym-Combine`):** Collapses Combine BulkSNR to `10.74 dB` (blk64) / `15.67 dB` (blk16 unrotated) under $\pm 12\sigma$ outliers.
- **D2 (`SW-Had-NVFP4-A2A` on $B \le 4$ decode):** `0.36×–0.84×` net slowdown (`21.80 µs` vs `7.74 µs` at $B=1$) below $M^*_{\text{sw,NVL5}} = 12.67\text{ MB}$.
- **D3 (`Flat-NVFP4-CrossRack` at `EP=144, 256`):** `5.86×–9.01×` slower than `RailAlign-NVL72-HierA2A` due to redundant IB copies and per-GPU Zipf skew on `100 GB/s` IB.
- **D4 (`Ungated-NVLS-Top2`):** Wastes `75.0%` of NVLink-5 RX bandwidth on `G=8` multicast groups, causing `2.23×–2.46×` net slowdown.

---

## Reproduction & Verification

```bash
/usr/bin/lean fp4-nvlink5-moe-alltoall/proofs.lean
python3 fp4-nvlink5-moe-alltoall/verify.py
pytest -q fp4-nvlink5-moe-alltoall/
python3 fp4-nvlink5-moe-alltoall/run_benchmarks.py
```
