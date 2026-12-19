# BlueField-4 / SmartNIC DPU Asynchronous Collective & Gradient-Compression Offload (`smartnic-dpu-collective-offload/`)

## Problem Statement
During overlapped backward-pass AllReduce on 132-SM Blackwell-class GPUs, standard GPU-driven NCCL steals 16 persistent SMs (`12.1%` of the chip), pushing tuned 132-CTA GEMMs across the wave-quantization cliff (1 wave $\to$ 2 waves) and slowing steps to `31.648 ms`. Conversely, naive DPU offload via synchronous host-DRAM bounce buffers serializes PCIe + ARM software compression and stalls steps to `137.660 ms`.

## Pathways & Headline Results
| Pathway | Verdict | Free GPU SMs | GEMM Waves | Overlapped Step (ms) | Wire Traffic (MB/layer) | Exact? |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`DPU-ZeroSM-AsyncAllReduce`** (Novel 1) | `[PROMISING]` | **132 / 132** | **1** | **20.904** (**1.51x** vs F1) | 126.00 | Bit-exact FP32 (`0.0` err) |
| **`DPU-Inline-BlockFP8-Compress`** (Novel 2) | `[PROMISING]` | **132 / 132** | **1** | **18.400** (**1.72x** vs F1, **7.48x** vs F2; 0% comm overhead) | **32.48** (**3.88x** less) | Exact EF conservation (`0.00e+00`, relL2 `3.78e-3`) |
| `GPU-SM-Stealing-NCCL` (F1) | `[NOT PROMISING]` | 116 / 132 | 2 (cliff) | 31.648 | 126.00 | Exact (wave-quantization stall) |
| `Unpipelined-DPU-CPU-Copy` (F2) | `[NOT PROMISING]` | 132 / 132 | 1 | 137.660 | 32.48 | Exact EF (7.48x comm stall) |

## Reproduction
```bash
/usr/bin/lean smartnic-dpu-collective-offload/proofs.lean
python3 smartnic-dpu-collective-offload/verify.py
pytest -q smartnic-dpu-collective-offload/
```
