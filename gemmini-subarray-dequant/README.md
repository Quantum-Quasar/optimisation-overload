# Reconfigurable Sub-Array & On-the-Fly INT4 Dequantization for Gemmini

Architectural modeling, bit-exact software parity verification, and Chisel RTL interface specification for **Problem 3** of the *AI Compute Optimization Audit* (Section 8.3): dynamically partitioning a Weight-Stationary (WS) Gemmini systolic array into smaller sub-arrays during batch-1 LLM decode ($T=1$) while reverting to monolithic $D\times D$ execution during prefill ($T=512$), paired with SRAM-to-array boundary INT4-to-FP16/BF16 on-the-fly dequantization.

## Why Unmodified Gemmini Collapses on Batch-1 Decode

In a monolithic $D \times D$ Weight-Stationary systolic array, preloading a $D \times D$ weight tile requires $D$ cycles (1 row/cycle), while batch-1 decode ($T=1$) injects only 1 activation vector per weight tile. Even with double-buffered weight registers and infinite DRAM bandwidth, steady-state MAC utilization is structurally capped at $1/D$ ($6.25\%$ on $16\times 16$; $3.125\%$ on $32\times 32$).

Partitioning the physical $D \times D$ mesh into $P = (D/d)^2$ independent $d \times d$ sub-arrays cuts per-tile preload latency from $D \to d$ cycles, lifting the structural utilization ceiling from $1/D \to 1/d$ ($D/d \times$ gain). Pairing this with **INT4 group-quantized ($G=64$) boundary dequantization** delivers the required $D/d \times$ higher weight-delivery rate within the **exact same SRAM read bandwidth** as a monolithic FP16 array ($16 \times (4\times 4)$ INT4 on $16\times 16$ and $16 \times (8\times 8)$ INT4 on $32\times 32$ both match monolithic FP16 SRAM port width at $32\text{--}68\text{ B/cycle}$), while cutting off-chip DRAM weight traffic by $3.76\times$.

---

## Repository Contents

| File | Purpose |
| :--- | :--- |
| `gemmini_sim.py` | Cycle-level, roofline (SRAM + DRAM), 22nm energy/area, and critical-path frequency sensitivity simulator across Llama-3-8B and Gemma-2-2B. |
| `test_dequant_parity.py` | Bit-exact software quantized GEMV parity test suite (signed/unsigned packed INT4, FP16 & BF16 RNE boundary dequantization, sub-array K-reduction tree, non-multiple edge padding). |
| `SubArrayDequantSpec.scala` | Concise Chisel RTL interface sketch (`SubArrayMode`, pipelined `BoundaryDequantLane`, `ReconfigurableMeshIO`, `SubArrayReductionTreeIO`). |
| `sim_results.json` | Machine-readable output from `gemmini_sim.py --dram-bw 64`. |

---

## Quick Reproduction

```bash
python3 test_dequant_parity.py
python3 gemmini_sim.py --dram-bw 64 --json-out sim_results.json
```

---

## Measured Simulation Results (`f0 = 1.0 GHz`, `DRAM = 64 GB/s`, 22nm Tech Model)

### 1. Batch-1 Decode ($T=1$) — Llama-3-8B (32 Layers) & Gemma-2-2B (26 Layers)

| Model | Architecture | Cycles/Token | Latency (ms/tok) | MAC Util % | Speedup vs FP16 | DRAM (MB) | Energy (mJ/tok) | Bottleneck |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Llama-3-8B** | `Base-16x16-FP16` | 440,250,368 | 440.250 | 6.19% | 1.00x | 13,963.9 | 130.59 | Compute/Preload |
| **Llama-3-8B** | `Base-16x16-INT8` | 440,250,368 | 440.250 | 6.19% | 1.00x | 6,981.9 | 64.08 | Compute/Preload |
| **Llama-3-8B** | `Prop-16x16-4x(8x8)-INT4` | 220,254,208 | 220.254 | 12.38% | **2.00x** | 3,713.0 | 43.43 | Compute/Preload |
| **Llama-3-8B** | `Prop-16x16-16x(4x4)-INT4` | 110,256,128 | 110.256 | **24.73%** | **3.99x** | 3,713.0 | **42.30** | Compute/Preload |
| **Llama-3-8B** | `Base-32x32-FP16` | 256,689,184 | 256.689 | 2.66% | 1.00x | 13,963.9 | 133.44 | DRAM-BW |
| **Llama-3-8B** | `Base-32x32-INT8` | 222,189,568 | 222.190 | 3.07% | 1.16x | 6,981.9 | 64.58 | Compute/Preload |
| **Llama-3-8B** | `Prop-32x32-16x(8x8)-INT4` | 68,253,952 | 68.254 | **9.99%** | **3.76x** | 3,713.0 | **42.99** | DRAM-BW |
| **Llama-3-8B** | `Prop-32x32-64x(4x4)-INT4` | 68,253,952 | 68.254 | 9.99% | 3.76x | 3,713.0 | 43.06 | DRAM-BW |
| **Gemma-2-2B** | `Base-16x16-FP16` | 128,589,760 | 128.590 | 6.15% | 1.00x | 4,051.1 | 37.90 | Compute/Preload |
| **Gemma-2-2B** | `Prop-16x16-16x(4x4)-INT4` | 32,246,656 | 32.247 | **24.52%** | **3.99x** | 1,078.0 | **12.28** | Compute/Preload |
| **Gemma-2-2B** | `Base-32x32-FP16` | 74,469,694 | 74.470 | 2.65% | 1.00x | 4,051.1 | 38.71 | DRAM-BW |
| **Gemma-2-2B** | `Prop-32x32-16x(8x8)-INT4` | 19,816,108 | 19.816 | **9.98%** | **3.76x** | 1,078.0 | **12.48** | DRAM-BW |

**Key Roofline Takeaway:** On $32\times 32$ at 64 GB/s DRAM, `16x(8x8)` already saturates off-chip DRAM bandwidth (`3.76x` speedup); finer `64x(4x4)` partitioning adds zero decode speedup until DRAM bandwidth reaches 128–256 GB/s (where `64x(4x4)` unlocks **`6.51x`–`7.96x`** speedup, `34.13–27.91 ms/tok`).

### 2. Prefill ($T=512$) — Dynamic Reversion to Monolithic Mode

During prefill, the array switches back to monolithic $D \times D$ mode, preserving **`99.53%–99.88%`** MAC utilization (`27.295 ms/tok` on $16\times 16$ and `6.848 ms/tok` on $32\times 32$ for Llama-3-8B; `7.924 ms/tok` and `1.993 ms/tok` for Gemma-2-2B) with `<0.01%` cycle overhead from the 1-stage dequant pipeline, while cutting prefill DRAM bytes by $2.6\times$ (`16.64 GB -> 6.39 GB` on Llama-3-8B).

### 3. Estimated 22nm Area Overhead & Critical-Path Clock-Drop Inversion

| Architecture | Total Tile (mm²) | Array-Only OH % | Total-Tile OH % | Decode Break-Even Δf | Prefill Break-Even Δf | E2E (512p+128d) Break-Even Δf | Decode Speedup @ 20% Δf |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Prop-16x16-4x(8x8)-INT4` | 0.876 | 4.86% | **2.10%** | 50.0% | 0.0% | 40.0% | 1.60x |
| `Prop-16x16-16x(4x4)-INT4` | 0.896 | 10.21% | **4.42%** | 75.0% | 0.0% | 60.1% | 3.19x |
| `Prop-32x32-16x(8x8)-INT4` | 2.529 | 4.80% | **2.90%** | 78.3% | 0.0% | 70.8% | 3.69x |
| `Prop-32x32-64x(4x4)-INT4` | 2.608 | 10.16% | **6.14%** | 89.1% | 0.0% | 80.5% | 3.76x |

* **Hypothesis Gate ($>3\times$ decode util, $<10\%$ area):** **PASS** — `Prop-16x16-16x(4x4)-INT4` (`3.99x` util, `4.42%` tile area) and `Prop-32x32-16x(8x8)-INT4` (`3.76x` util, `2.90%` tile area) both clear both gates.
* **Falsification Gate (Clock Frequency Sensitivity):** Decode alone tolerates up to `75%–78%` clock degradation before inverting, **but compute-bound prefill ($T=512$) has a `0.0%` clock-drop tolerance** (any frequency drop directly hurts TTFT). Consequently, **1-stage pipelining at the SRAM-to-array dequant boundary** (modeled in `SubArrayDequantSpec.scala`) is essential to keep $\Delta f \approx 0\%$.

---

## Bit-Exact Software Parity Test Status

`python3 test_dequant_parity.py` — **6/6 PASS (100%)**:
1. `test_int4_nibble_pack_unpack_exact`: Bit-exact round-trip of signed INT4 `[-8..7]` low/high nibble packing.
2. `test_bit_exact_integer_valued_parity_all_partitions`: **0-ULP bit-identical** output across `16x16`, `4x(8x8)`, `16x(4x4)`, `32x32`, `16x(8x8)`, and `64x(4x4)` partitions vs. FP32 reference.
3. `test_fp16_and_bf16_scaled_llm_shapes`: Max absolute error `< 2e-5` across FP16 & BF16 RNE dequantization, $G \in \{32, 64, 128\}$, and scaled Llama-3-8B / Gemma-2-2B projection shapes.
4. `test_non_multiple_dimensions_padding_masking`: Verified hardware zero-padding/masking on odd shapes (`19x27`, `65x33`, `131x50`).
5. `test_asymmetric_zero_point_int4_parity`: Verified unsigned INT4 `[0..15]` + per-group zero-point parity.
6. `test_quantization_accuracy_vs_fp32_unquantized`: Verified INT4 $G=64$ GEMV cosine similarity `> 0.990` (measured `0.9937` vs. theoretical Gaussian absmax SQNR `0.9934`).

---

## Ideas & Next Steps for Loop 2

1. **Verilator RTL & OpenROAD Synthesis Closure:** Compile `SubArrayDequantSpec.scala` inside Chipyard/Gemmini with HardFloat `MulRecFN` FP16 scale multipliers, run Verilator cycle-accurate validation against `gemmini_sim.py` (verifying SRAM bank conflict stalls and double-buffer DMA overlap), and synthesize in OpenROAD (ASAP7 / Sky130 / NanGate45) to measure true post-route $\Delta f$ and area.
2. **Mixed-Batch / Speculative Decoding ($T \in \{2, 4, 8\}$) Adaptive Mode Selection:** When running EAGLE-3 or speculative verification ($T=4\text{--}8$), optimal sub-array granularity shifts dynamically ($d^* \approx \min(D, \text{next\_pow2}(T))$). Add a runtime hardware/compiler cost model in Gemmini's `ExecuteController` to pick `MONOLITHIC` vs. `QUAD_8X8` vs. `HEX_4X4` per GEMM instruction.
3. **OCP MXFP4 / LUT-Based Non-Uniform Dequantization (NF4 / QTIP-lite):** Replace the 31-entry uniform INT4-to-FP16 LUT in `BoundaryDequantLane` with a programmable 16-entry FP16 codebook LUT + 8-bit E8M0 shared microscaling exponent (MXFP4) — adding `<0.5%` tile area while supporting FP4/NF4/non-uniform quantization at zero extra SRAM bandwidth.
