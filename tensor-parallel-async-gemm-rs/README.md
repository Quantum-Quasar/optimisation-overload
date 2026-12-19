# Fine-Grained Tile-Pipelined GEMM + ReduceScatter / AllGather Overlap (`tensor-parallel-async-gemm-rs`)

Wave 53 research lab modeling 8-GPU NVLink-5 Tensor Parallelism (Async-TP / Flux) on a 32-layer Transformer MLP ($M=4096, K=8192, N=28672$, BF16, 900 TFLOP/s Tensor Core, 450 GB/s unidirectional NVLink-5 ring).

## Pathways Tested
1. **Novel Algorithm 1 — `Flux-TilePipe-GEMM-RS`**: 16-tile swizzled RowParallel GEMM + fused TMA/NVLink-DMA ReduceScatter overlap.
2. **Novel Algorithm 2 — `AsyncTP-Swizzled-AG-GEMM` (Full Async-TP)**: Combines $T$-stage consumer-producer swizzled AllGather+ColGEMM with Flux-TilePipe RowGEMM+RS, eliminating both TP barriers.
3. **Falsified Baseline F1 — `Sync-TP-Bulk-Barrier`**: Synchronous Megatron-LM bulk AG -> Barrier -> GEMM -> Barrier -> bulk RS.
4. **Falsified Baseline F2 — `OverTiled-MicroChunk-TP`**: 256-tile micro-chunking (16 rows/tile) causing 35% Tensor Core utilization collapse and launch overhead blowup.

## Headline Quantitative Results (32 Layers, $T=8$, $M=4096$)
| Pathway | Verdict | 32-Layer Step Time | Collective Overlap | TC Utilization | FP64 Parity (`relL2`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Flux-TilePipe-GEMM-RS` (C1) | `[PROMISING]` | **21.982 ms** (`1.19x` vs F1, `1.50x` vs F2) | **92.37%** (RS) | 100% | `4.09e-16` |
| `AsyncTP-Swizzled-AG-GEMM` (C2) | `[PROMISING]` | **17.422 ms** (`1.51x` vs F1, `1.90x` vs F2) | **96.51%** (AG+RS) | 100% | `0.00e+00` / `4.09e-16` |
| `Sync-TP-Bulk-Barrier` (F1) | `[NOT PROMISING]` | 26.223 ms | 0.00% | 100% | exact |
| `OverTiled-MicroChunk-TP` (F2) | `[NOT PROMISING]` | 33.059 ms | degraded | **35%** | exact |

## Reproduction
```bash
/usr/bin/lean tensor-parallel-async-gemm-rs/proofs.lean
python3 tensor-parallel-async-gemm-rs/verify.py
pytest -q tensor-parallel-async-gemm-rs/
```
