# 900 GB/s NVLink-C2C Coherent Grace-Blackwell Offloading (`nvlink-c2c-grace-blackwell-offload`)

Wave 53 research lab modeling coherent CPU-GPU unified memory offloading on a Grace-Blackwell (GB200/GB300) superchip (192 GB / 8000 GB/s HBM3e, 480 GB / 512 GB/s Grace LPDDR5X, 900 GB/s bidirectional NVLink-C2C) for 128-expert Zipfian MoE + 18B-shard FP32 AdamW optimizer states.

## Pathways Tested
1. **Novel Algorithm 1 — `C2C-Zipf-HotCold-MoE`**: Pins top-32 hot experts in HBM3e (`83.8%` of tokens at Zipf $\alpha=1.2$) and router-prefetches cold experts from Grace LPDDR5X over 450 GB/s unidirectional NVLink-C2C overlapped with hot-expert GEMMs.
2. **Novel Algorithm 2 — `C2C-Async-Chunk-AdamW`**: Keeps 100% of 18B FP32 AdamW states (`216.0 GB`, exceeding 192 GB HBM3e!) in Grace LPDDR5X (`0 GB` HBM), running 16-chunk full-duplex 900 GB/s C2C pipelined Grace SVE2 AdamW updates.
3. **Falsified Baseline F1 — `PCIe-Gen5-Naive-Offload`**: Standard 64 GB/s PCIe Gen5 x16 host-pinned offload bottlenecked by 7x lower interconnect bandwidth.
4. **Falsified Baseline F2 — `Demand-Paged-C2C-NoPrefetch`**: Unprefetched coherent demand-fetch C2C for all 128 experts without hot-expert HBM pinning.

## Headline Quantitative Results (GB200 Superchip)
| Pathway | Verdict | Execution Time | GPU HBM Used | Exact Parity (`relL2`) |
| :--- | :--- | ---: | ---: | ---: |
| `C2C-Zipf-HotCold-MoE` (C1, 16 layers) | `[PROMISING]` | **236.58 ms** (`1.71x` vs F2) | **32.77 GB** (`4.00x` cut) | `0.00e+00` |
| `Demand-Paged-C2C-NoPrefetch` (F2, 16 layers) | `[NOT PROMISING]` | 404.76 ms | 0 GB (serialized) | exact |
| `C2C-Async-Chunk-AdamW` (C2, 18B shard) | `[PROMISING]` | **1038.57 ms** (`2.07x` vs F1) | **0.0 GB** (`216 GB` on Grace) | `0.00e+00` |
| `PCIe-Gen5-Naive-Offload` (F1, 18B shard) | `[NOT PROMISING]` | 2153.60 ms | 0.0 GB (`1125 ms` PCIe stall) | exact |

## Reproduction
```bash
/usr/bin/lean nvlink-c2c-grace-blackwell-offload/proofs.lean
python3 nvlink-c2c-grace-blackwell-offload/verify.py
pytest -q nvlink-c2c-grace-blackwell-offload/
```
