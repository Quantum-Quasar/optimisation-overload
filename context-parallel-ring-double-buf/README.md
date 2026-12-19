# Double-Buffered Asynchronous Ring-Attention Context Parallelism (`context-parallel-ring-double-buf`)

Wave 53 research lab modeling 16-rank inter-node InfiniBand Context Parallelism (256K sequence length, 64 Q heads, 8 GQA KV heads, $d=128$, BF16 KV, 700 TFLOP/s GPU, 50 GB/s unidirectional IB NDR, 18 $\mu$s RDMA RTT).

## Pathways Tested
1. **Novel Algorithm 1 — `DB-ZigZag-RingAttn`**: Double-buffered asynchronous RDMA `Isend/Irecv` paired with `(r, 2P-1-r)` zig-zag causal striping.
2. **Novel Algorithm 2 — `Adaptive-Chunk-RingCP`**: Adaptive sub-chunk micro-pipelining ($C^* = 16$) cutting double-buffer KV staging footprint by $16\times$ while preserving 100% IB latency hiding.
3. **Falsified Baseline F1 — `SingleBuf-Sync-RingAttn`**: Single-buffered synchronous Ring-Attention serializing compute + IB transfer on every hop.
4. **Falsified Baseline F2 — `Naive-Contiguous-Causal-Ring`**: Contiguous causal block assignment causing a $31/16 = 1.94\times$ causal straggler imbalance.

## Headline Quantitative Results (32 Layers, $S=262{,}144$, $P=16$)
| Pathway | Verdict | 32-Layer Step Time | IB Overlap | KV Staging Buffer | FP64 Parity (`relL2`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `DB-ZigZag-RingAttn` (C1) | `[PROMISING]` | **3216.857 ms** (`1.20x` vs F1, `1.94x` vs F2) | **100.0%** | 128.00 MB | `4.23e-16` |
| `Adaptive-Chunk-RingCP` (C2) | `[PROMISING]` | **3216.857 ms** (`1.20x` vs F1, `1.94x` vs F2) | **100.0%** | **8.00 MB** (`16x` smaller) | `4.37e-16` |
| `SingleBuf-Sync-RingAttn` (F1) | `[NOT PROMISING]` | 3869.742 ms | 0.0% | 64.00 MB | exact |
| `Naive-Contiguous-Causal-Ring` (F2) | `[NOT PROMISING]` | 6232.660 ms | 100.0% (imbalanced) | 128.00 MB | exact |

## Reproduction
```bash
/usr/bin/lean context-parallel-ring-double-buf/proofs.lean
python3 context-parallel-ring-double-buf/verify.py
pytest -q context-parallel-ring-double-buf/
```
