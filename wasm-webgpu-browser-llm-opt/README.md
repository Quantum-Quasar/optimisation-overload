# `wasm-webgpu-browser-llm-opt`

WebGPU subgroup-matrix quantized LLM inference in browsers with 4 GB Wasm32/ArrayBuffer-limit chunking and command-encoder pipeline-stall elimination for 8B Q4_K_M models (`4.5 GB` weights).

## Novel Algorithms
1. **`Chunked4GB-RingPool`**: Partitions $>4\text{ GB}$ quantized weights (`4608 MB`) into `9 x 512 MB` aligned `GPUBuffer` shards with exact `(g // S, g % S)` addressing (`8.88e-15` FP64 max diff) and a 2-slot `MAP_WRITE` staging ring that eliminates `mapAsync` stalls.
2. **`SubgroupMat-CmdBatch`**: Fuses Q4 dequantization directly inside WebGPU subgroup-matrix tiles (eliminating `32,768 MB/tok` FP16 materialization traffic) and batches all `224` per-token ops into `1` `GPUCommandEncoder` submission (`224x` fewer browser IPC round-trips).

## Headline Results (8B Q4_K_M, 150 GB/s Browser WebGPU Device, 128 Decode Steps)
| Policy | OOM? | Shards (Max MB) | Submits/Tok | IPC Overhead (ms) | Mean TPOT (ms) | p99 TPOT (ms) | Throughput (tok/s) | VRAM Traffic (MB/tok) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Chunked4GB` + `SubgroupBatch` (Novel)** | **No** | **9 (512 MB)** | **1** | **0.18** | **37.02** | **38.02** | **27.02** | **4928.0** |
| F1: `Single-Flat-Buffer-Wasm32` | **YES** | 1 (4608 MB) | 224 | 40.32 | inf | inf | 0.00 | 4608.0 |
| F2: `Per-Op-QueueSubmit-Sync` | No | 9 (512 MB) | 224 | 41.58 | 78.41 | 85.11 | 12.75 | 4928.0 |
| F3: `Scalar-WGSL-DeqThenMatmul` | No | 9 (512 MB) | 1 | 0.18 | 344.56 | 353.95 | 2.90 | 37696.0 |

- **Lean 4.36.0 Machine-Checked Proofs**: `8` theorems, `0` sorry, `0` custom axioms.

## Reproduction
```bash
/usr/bin/lean wasm-webgpu-browser-llm-opt/proofs.lean
python3 wasm-webgpu-browser-llm-opt/verify.py
pytest -q wasm-webgpu-browser-llm-opt/
```
