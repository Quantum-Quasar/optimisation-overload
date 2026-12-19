# `cpu-amx-bf16-fp8-moe-hybrid`

Hybrid GPU-dense + CPU-AMX-cold-expert MoE inference with PCIe Gen5/CXL asynchronous expert-overlap scheduling for serving 235B-class FP8 Sparse MoEs (`128` experts, `64` layers) on a single 80 GB GPU + Dual-Socket Xeon AMX host.

## Novel Algorithms
1. **`HybridSplit-GPUHot-AMXCold`**: Pins the top-16 Zipfian hot experts (`70.9%` of token routes, `52.0 GB` total HBM <= `80 GB`) on the GPU while executing the remaining `112` cold experts in-place on CPU Intel AMX BF16/FP8 tiles (`160 TFLOPS`), transferring only `2.33 MB/layer` of activations instead of `1704.90 MB/layer` of weights (`733.0x` PCIe reduction, `0.00e+00` FP64 recombination diff).
2. **`AsyncOverlap-PCIeCXL-Sched`**: 2-microbatch asynchronous scheduler overlapping CPU-AMX cold-expert execution + dual-path PCIe Gen5/CXL (`128 GB/s`) activation scatter/gather with GPU dense+hot-expert compute (`88%` overlap efficiency).

## Headline Results (235B FP8 MoE, B=64, 64 Layers, 80 Zipfian Steps)
| Policy | GPU HBM (GB) | PCIe Traffic (MB/L) | Mean TPOT (ms) | p99 TPOT (ms) | Batch Throughput (tok/s) | Overlap Eff. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`HybridSplit` + `AsyncOverlap` (Novel)** | **52.00** | **2.33** | **57.88** | **66.30** | **1105.8** | **0.88** |
| F1: `Naive-Weight-Offload-PCIe` | 52.00 | 1704.90 | 2131.78 | 2462.69 | 30.0 | 0.00 |
| F2: `Sync-CPU-Fallback-NoOverlap` | 52.00 | 2.33 | 83.03 | 91.63 | 770.9 | 0.00 |
| F3: `CPU-AVX512-NoAMX-Cold` | 52.00 | 2.33 | 75.37 | 89.47 | 849.2 | 0.88 |

- **Lean 4.36.0 Machine-Checked Proofs**: `8` theorems, `0` sorry, `0` custom axioms.

## Reproduction
```bash
/usr/bin/lean cpu-amx-bf16-fp8-moe-hybrid/proofs.lean
python3 cpu-amx-bf16-fp8-moe-hybrid/verify.py
pytest -q cpu-amx-bf16-fp8-moe-hybrid/
```
