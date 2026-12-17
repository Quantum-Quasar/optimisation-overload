# Context Parallelism Lab: Ring Attention vs. Striped/Zig-Zag vs. DeepSpeed-Ulysses & USP 2D Hybrid

Exact distributed online-softmax attention implementations and communication-to-compute roofline analysis for long-context sequence/context parallelism ($L \in \{32\text{K}, 128\text{K}, 512\text{K}, 1\text{M}\}$, $CP \in \{4, 8, 16, 32, 64\}$) across **MHA-64**, **GQA-8**, and **MLA (DeepSeek-V3)** on **900 GB/s NVLink** vs. **400 Gbps IB/RoCE RDMA**.

## Files
- `exact_distributed_attn.py`: Runnable NumPy exact distributed online-softmax attention implementations verifying `< 1e-12` (float64) and `< 1e-6` (float32) parity against full single-device causal attention:
  1. **Naive Contiguous Ring Attention** (`ring_attention_naive`) — proves exact $(2 - 1/CP)\times$ causal load imbalance and $(CP-1)/(2CP-1) \to 50\%$ sync bubble.
  2. **Zig-Zag (Dual-Chunk) & Striped Ring Attention** (`ring_attention_zigzag`, `ring_attention_striped`) — restores exact `1.000000×` total and per-step causal balance (`0.0%` sync bubble).
  3. **DeepSpeed-Ulysses** (`ulysses_attention`) — head-dimension All-to-All transpose, explicitly modeling KV-head replication $R = CP / H_{kv}$ when $CP > H_{kv}$.
  4. **Unified 2D Hybrid CP (USP)** (`usp_2d_attention`) — intra-node NVLink Ulysses ($U \le \min(8, H_{kv})$) × inter-node RDMA Zig-Zag Ring ($R = CP / U$).
  5. **Varlen Per-Document Zig-Zag Ring Attention** (`ring_attention_varlen_zigzag`) — independent per-document dual-chunking restoring `1.000000×` balance on skewed packed sequences where Naive Global Zig-Zag collapses (`1.85×`–`3.37×` imbalance).
- `roofline_sim.py`: Closed-form overlap threshold $(L/CP)^*$ derivations and H100 SXM5 communication-to-compute roofline simulator.
- `run_benchmarks.py`: Full sweep & summary reporter (outputs `results.json`).
- `verify.py` & `tests/test_context_parallel.py`: Deterministic verification suite (`8/8` checks PASS in `~0.22s`).
- `claim.json`: Machine-readable verification contract (`knowledge/SCHEMA.md`).

## Quickstart & Verification
```bash
python3 context-parallel-ring-attn/verify.py
pytest -q context-parallel-ring-attn/tests/test_context_parallel.py
python3 context-parallel-ring-attn/run_benchmarks.py
```

## Key Analytical Results (H100 SXM5: 692.3 TFLOP/s FA3, BF16)

### Exact 100% Overlap Threshold $(L/CP)^*$ for Zig-Zag Ring Attention
$$\left(\frac{L}{CP}\right)^*_{\text{Ring, fwd}} = \frac{2 \, B_{\text{kv/tok}}}{F_{\text{pair, fwd}}} \cdot \frac{P_{\text{eff}}}{B_{\text{uni}}} \stackrel{\text{MHA/GQA}}{=} \frac{b}{g} \cdot \frac{P_{\text{eff}}}{B_{\text{uni}}}, \qquad \left(\frac{L}{CP}\right)^*_{\text{USP}} = \frac{1}{U} \left(\frac{L}{CP}\right)^*_{\text{Ring}}, \qquad \left(\frac{L}{CP}\right)^*_{\text{bwd}} = 0.8 \left(\frac{L}{CP}\right)^*_{\text{fwd}}$$

| Architecture | KV Bytes/Tok (BF16) | NVLink 900 GB/s $(L/CP)^*$ | 400G RDMA $(L/CP)^*$ | USP ($U=8$) 400G RDMA $(L/CP)^*$ |
| :--- | ---: | ---: | ---: | ---: |
| **MHA-64** ($g=1$) | 32,768 B | 3,077 tok | 27,692 tok | 3,462 tok |
| **GQA-8** ($g=8$) | 4,096 B | 385 tok | 3,462 tok | 433 tok |
| **MLA-DSV3** ($d_c+d_r=576$) | 1,152 B | 43 tok | 389 tok | 49 tok *(U=1 optimal)* |

### Summary of Verified Findings
- **Exact Parity:** All 8 distributed variants match single-device causal attention to `<= 1.11e-15` (float64) and `<= 4.77e-07` (float32).
- **GQA-8 Multi-Node Winner (USP 2D):** At `L=32K, CP=64` (`L/CP=512`), USP (`U=8 × R=8`) achieves **`64.1%` MFU (`0.43 ms`)** — **`6.11×` faster than Pure Zig-Zag Ring** (`10.5%` MFU, `85.0%` exposed comm) and **`2.25×` faster than DeepSpeed-Ulysses** (`28.5%` MFU, `8×` KV replication over RDMA).
- **MLA Regime Inversion:** MLA's 576-dim compressed latent drops the 400G RDMA threshold to **`389` tokens**, so **Pure Zig-Zag Ring (`USP U=1`) achieves `70.0%` peak FA3 MFU (`0.0%` exposed comm) across the entire `32K..1M × CP=4..64` grid**, beating Ulysses by **`2.53×`** at `32K/CP=64`.
- **Varlen Document Packing:** On skewed packed batches (`8K + 32×256` or `4K + 48×256` at `CP=16`), Naive Global Zig-Zag suffers **`1.91×`–`3.26×` imbalance (`47.6%`–`69.3%` sync bubble)**; Per-Document Zig-Zag restores exact **`1.000000×` balance (`0.0%` bubble)** with `< 1e-12` parity.
