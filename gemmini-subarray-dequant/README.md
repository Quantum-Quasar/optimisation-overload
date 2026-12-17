# Reconfigurable Sub-Array & On-the-Fly INT4/NF4/MXFP4 Dequantization for Gemmini

Architectural modeling, multi-pathway hardware–software co-design comparison, bit-exact software parity verification, and synthesizable-style Chisel RTL specification for **Problem 3** of the *AI Compute Optimization Audit* (Section 8.3): dynamically partitioning a Weight-Stationary (WS) Gemmini systolic array into smaller sub-arrays during batch-1 and speculative/small-batch LLM decode while reverting to monolithic $D\times D$ execution during prefill ($T=512$), paired with a pipelined SRAM-to-array boundary unified 4-bit dequantizer.

---

## Repository Contents

| File | Purpose |
| :--- | :--- |
| `gemmini_sim.py` | Loop 1 cycle-level, roofline (SRAM + DRAM), 22nm energy/area, and critical-path frequency sensitivity simulator across Llama-3-8B and Gemma-2-2B. |
| `loop2_experiments.py` | Loop 2 multi-pathway benchmark: Pathway A (Unified LUT INT4/NF4/MXFP4/2:4 accuracy & energy), Pathway B (adaptive $d^*(T)$ + XOR-swizzled SRAM bank-conflict & stall simulation), and Pathway C (WS vs. 2D-OS vs. K-Split OS vs. 2:4 Sparse+INT4 showdown). |
| `rtl_area_timing_model.py` | Pathway D analytical 22nm FO4 critical-path timing closure & NAND2-equivalent gate-level area model. |
| `test_dequant_parity.py` | Bit-exact software parity test suite (**7/7 PASS**) covering INT4 (sym/asym), NF4, OCP MXFP4 (E2M1+E8M0), sub-array K-reduction tree, XOR bank bijection, K-Split OS parity, and 2:4 sparse+INT4 parity. |
| `SubArrayDequantSpec.scala` | Full synthesizable-style Chisel RTL hierarchy (`UnifiedBoundaryDequantLane`, `SramBankConflictArbiter`, `SubArrayCutMux`, `SubArrayReductionTree`, `ReconfigurableGemminiMesh`). |
| `sim_results.json`, `loop2_results.json`, `rtl_timing_area.json` | Machine-readable JSON dumps of all measured runs. |

## Quick Reproduction

```bash
python3 test_dequant_parity.py
python3 gemmini_sim.py --dram-bw 64 --json-out sim_results.json
python3 loop2_experiments.py
python3 rtl_area_timing_model.py
```

---

## Loop 1 Baseline Results (`f0 = 1.0 GHz`, `DRAM = 64 GB/s`, 22nm)

In a monolithic $D \times D$ WS systolic array, weight preload takes $D$ cycles while batch-1 decode streams only 1 activation vector, capping steady-state MAC utilization at $1/D$ ($6.25\%$ on $16\times 16$; $3.125\%$ on $32\times 32$). Partitioning into $P=(D/d)^2$ sub-arrays cuts preload to $d$ cycles ($D/d\times$ utilization gain), and boundary INT4 dequantization delivers the $D/d\times$ higher weight rate within the **exact same SRAM port bandwidth** as monolithic FP16.

| Model | Architecture | T=1 Latency (ms/tok) | T=1 MAC Util % | Speedup vs FP16 | DRAM (MB) | Energy (mJ/tok) | Total-Tile Area OH |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Llama-3-8B** | `Base-16x16-FP16` | 440.250 | 6.19% | 1.00x | 13,963.9 | 130.59 | 0.00% |
| **Llama-3-8B** | `Base-16x16-INT8` | 440.250 | 6.19% | 1.00x | 6,981.9 | 64.08 | — |
| **Llama-3-8B** | `Prop-16x16-16x(4x4)-INT4` | **110.256** | **24.73%** | **3.99x** | 3,713.0 | **42.30** | **4.42%** |
| **Llama-3-8B** | `Base-32x32-FP16` | 256.689 | 2.66% | 1.00x | 13,963.9 | 133.44 | 0.00% |
| **Llama-3-8B** | `Prop-32x32-16x(8x8)-INT4` | **68.254** | **9.99%** | **3.76x** | 3,713.0 | **42.99** | **2.90%** |
| **Gemma-2-2B** | `Base-16x16-FP16` | 128.590 | 6.15% | 1.00x | 4,051.1 | 37.90 | 0.00% |
| **Gemma-2-2B** | `Prop-16x16-16x(4x4)-INT4` | **32.247** | **24.52%** | **3.99x** | 1,078.0 | **12.28** | **4.42%** |
| **Gemma-2-2B** | `Prop-32x32-16x(8x8)-INT4` | **19.816** | **9.98%** | **3.76x** | 1,078.0 | **12.48** | **2.90%** |

During prefill ($T=512$), dynamic reversion to monolithic mode preserves **`99.53%–99.88%`** MAC utilization (`<0.01%` cycle overhead) while cutting prefill DRAM traffic by `2.60x`.

---

## Loop 2 Deep Research: Four Competing Co-Design Pathways

### Pathway A: Unified 16-Entry Programmable LUT + E8M0 Microscaling (INT4 vs. NF4 vs. OCP MXFP4 vs. 2:4+INT4)

Replacing the uniform INT4 unpacker with a shared 16-entry FP16 codebook LUT + dual-mode scaler (8-bit E8M0 exponent-add fast path for OCP MXFP4 vs. FP16 scale-mul for INT4/NF4) adds only **`+0.34%–0.50%`** total-tile area (`4.17% -> 4.67%` on $16\times 16$; `2.80% -> 3.14%` on $32\times 32$) while supporting all three dense 4-bit formats at identical `0.53125 B/weight` bandwidth:

| Weight Distribution | Format | B/Weight | Deq Energy (pJ) | SQNR (dB) | GEMV CosSim | GEMV Rel-L2 % |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Clean Gaussian** | INT4-Sym ($G=64$, FP16 scale) | 0.53125 | 0.18 | 19.37 | 0.99461 | 10.53% |
| **Clean Gaussian** | **NF4 ($G=64$, FP16 scale)** | 0.53125 | 0.19 | **20.73** | **0.99586** | **9.10%** |
| **Clean Gaussian** | OCP MXFP4 (E2M1+E8M0, $G=32$) | 0.53125 | **0.11** | 18.52 | 0.99282 | 11.97% |
| **Clean Gaussian** | 2:4 Sparse + INT4 ($G=64$) *(Loss)* | 0.40625 | 0.15 | 8.60 | 0.93284 | 36.26% |
| **Outlier-Heavy LLM (1.5% 10x)** | INT4-Sym ($G=64$, FP16 scale) | 0.53125 | 0.18 | 12.77 | 0.97517 | 22.83% |
| **Outlier-Heavy LLM (1.5% 10x)** | **NF4 ($G=64$, FP16 scale)** | 0.53125 | 0.19 | **16.52** | **0.98840** | **15.27%** |
| **Outlier-Heavy LLM (1.5% 10x)** | **OCP MXFP4 (E2M1+E8M0, $G=32$)** | 0.53125 | **0.11** | **15.25** | **0.98544** | **17.25%** |
| **Outlier-Heavy LLM (1.5% 10x)** | 2:4 Sparse + INT4 ($G=64$) *(Loss)* | 0.40625 | 0.15 | 10.44 | 0.95587 | 29.86% |

* **Key Findings:** On outlier-heavy LLM weights, uniform INT4 collapses by `-6.6 dB` (`12.77 dB`), whereas **NF4 (`+3.75 dB`)** and **OCP MXFP4 (`+2.48 dB`)** retain high fidelity — with MXFP4 cutting boundary dequantization energy by **`39%`** (`0.11 pJ`) and Stage-1 delay by **`41%`** (`38.0 FO4`). On clean Gaussians, MXFP4 trails NF4/INT4 slightly (`18.52 dB`) due to E8M0's coarse power-of-2 scale step. **Post-training 2:4 Sparse + INT4 fails accuracy (`8.60–10.44 dB`)** without QAT recovery.

---

### Pathway B: Adaptive Runtime Partitioning $d^*(T)$ & Cycle-Accurate SRAM Bank-Conflict Modeling

#### B1. Speculative Decoding & Small-Batch Sweep ($T \in \{1, 2, 4, 8, 16, 32, 512\}$, Llama-3-8B, 64 GB/s)

| Array $D$ | Batch/Tree $T$ | Optimal $d^*(T)$ | Mono INT4 (ms/tok, Util) | Adaptive $d^*(T)$ (ms/tok, Util) | Speedup vs Mono INT4 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16x16 | 1 | 4x4 | 440.337 (6.2%) | 130.704 (20.9%) | **3.37x** |
| 16x16 | 4 *(SpecDec)* | 4x4 | 110.084 (24.8%) | **27.564 (98.9%)** | **3.99x** |
| 16x16 | 8 *(EAGLE-3)* | 8x8 | 55.042 (49.5%) | **27.532 (99.0%)** | **2.00x** |
| 16x16 | 32 / 512 | 16x16 | 27.392 / 27.295 (99.5%+) | 27.392 / 27.295 (99.5%+) | 1.00x |
| 32x32 | 1 | 8x8 | 222.235 (3.1%) | 68.254 (10.0%) | **3.26x** |
| 32x32 | 8 *(EAGLE-3)* | 8x8 | 27.779 (24.5%) | **8.616 (79.1%)** | **3.22x** |
| 32x32 | 16 | 8x8 | 13.890 (49.1%) | **6.886 (99.0%)** | **2.02x** |
| 32x32 | 512 | 32x32 | 6.848 (99.5%) | 6.848 (99.5%) | 1.00x |

#### B2. Critical Failure Mode Exposed: Naive Row-Major SRAM Bank Conflicts vs. XOR Swizzling ($T=1$, 128 GB/s)

| Partition Config | Naive Row-Major (ms/tok, Stall %) | XOR-Swizzled (ms/tok, Stall %) | Swizzle Speedup |
| :--- | ---: | ---: | ---: |
| `16x16 -> 4x(8x8)` | 445.17 (49.0% stall) | **227.07 (0.0% stall)** | **1.96x** |
| `16x16 -> 16x(4x4)` | 348.81 (62.5% stall) | **130.70 (0.0% stall)** | **2.67x** |
| `32x32 -> 16x(8x8)` | 224.33 (72.9% stall) | **60.76 (0.0% stall)** | **3.69x** |
| `32x32 -> 64x(4x4)` | 148.89 (73.2% stall) | **39.84 (0.0% stall)** | **3.74x** |

**Takeaway:** Without XOR-swizzled SRAM banking (`SramBankConflictArbiter`), power-of-2 K-strides cause `49%–73%` bank-conflict stalls that completely erase sub-array gains on $32\times 32$ (`224.33 ms/tok` vs. monolithic `222.23 ms/tok`). XOR swizzling eliminates stalls to `0.0%`.

---

### Pathway C: Dataflow Showdown — WS vs. 2D-OS vs. K-Split OS vs. 2:4 Sparse+INT4 (Llama-3-8B)

| Array / DRAM | $T$ | WS-Mono (ms/tok) | WS-SubArray (ms/tok) | 2D-OS (ms/tok) | K-Split OS (ms/tok) | WS 2:4+INT4 (ms/tok) | WS-Sub vs K-Split OS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16x16 @ 64 GB/s | **1** | 440.337 | 130.704 | 438.961 | **118.621** | 84.684 | **0.91x** *(K-Split OS wins)* |
| 16x16 @ 64 GB/s | **2** | 220.169 | **65.352** | 219.480 | 118.620 | 42.342 | **1.82x** *(Crossover $T^*=2$)* |
| 16x16 @ 64 GB/s | **4** | 110.084 | **27.564** | 109.740 | 118.620 | 21.171 | **4.30x** |
| 16x16 @ 64 GB/s | **512** | 27.295 | **27.295** | 27.435 | 118.620 | 13.664 | **4.35x** |
| 32x32 @ 128 GB/s | **1** | 222.234 | 60.757 | 220.857 | **60.687** | 42.859 | **1.00x** *(Tie)* |
| 32x32 @ 128 GB/s | **2** | 111.117 | **19.918** | 110.429 | 60.687 | 13.078 | **3.05x** *(Crossover $T^*=2$)* |
| 32x32 @ 128 GB/s | **8** | 27.779 | **6.956** | 27.607 | 60.686 | 5.357 | **8.72x** |
| 32x32 @ 128 GB/s | **512** | 6.848 | **6.848** | 6.902 | 60.686 | 3.440 | **8.86x** |

* **Standard 2D-OS (`OS_2D`) loses on $T=1$:** Only $1/D$ PE rows are active, suffering the exact same $1/D$ collapse as monolithic WS (`438.96 ms/tok`).
* **Exact Crossover $T^* = 2$ for K-Split OS vs. WS Sub-Arrays:** K-Split OS eliminates weight-preload stalls and beats WS Sub-Arrays by `1.10x` at $T=1$ on $16\times 16$ (`118.62` vs. `130.70 ms/tok`), **but fails immediately at $T \ge 2$** because it cannot reuse weights across tokens (losing by **`1.82x–8.86x`** for $T \in [2, 512]$).
* **Hybrid 2:4 Sparse + INT4 (`WS_2_4`):** Fastest raw latency (`1.54x–1.99x` over dense WS Sub-Arrays), **but** incurs `7.01%–7.44%` tile area (`11.6%–17.2%` array-only) and severe post-training SQNR loss (`8.60–10.44 dB`), making it viable only with QAT-trained sparse checkpoints.

---

### Pathway D: Gate-Level FO4 Critical-Path Timing Closure & 22nm Area (`rtl_area_timing_model.py`)

Target: `1.0 GHz` (`1000 ps`), `FO4 = 8.5 ps`, FF overhead `= 12 FO4` $\Rightarrow$ **`105.6 FO4` combinational budget/stage**.

| Pipeline Stage / Path | Comb Delay (FO4) | Period (ps) | $F_{\max}$ (GHz) | Slack @ 1 GHz | Clock Drop $\Delta f$ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Baseline: FP16 MAC PE (Monolithic) | 94.0 | 901.0 | 1.11 | +11.6 FO4 | **0.0%** |
| **Unpipelined (0-stage) *(FAILS Falsification Gate)*** | **146.0** | **1343.0** | **0.74** | **-40.4 FO4** | **25.5%** |
| Pipelined Stage 1 (INT4/NF4): Arb $\to$ LUT16 $\to$ FP16 Scale | 64.0 | 646.0 | 1.55 | +41.6 FO4 | **0.0%** |
| Pipelined Stage 1 (MXFP4 E2M1+E8M0): Arb $\to$ LUT16 $\to$ ExpAdd | **38.0** | **425.0** | **2.35** | **+67.6 FO4** | **0.0%** |
| Pipelined Stage 2: CutMux $\to$ PE FP16 MAC | 95.5 | 913.8 | 1.09 | +10.1 FO4 | **0.0%** |
| Pipelined Stage 3: 1-Level FP32 Reduction Adder | 61.5 | 624.8 | 1.60 | +44.1 FO4 | **0.0%** |

| Configuration (22nm NAND2-Equiv) | Dequant (kG) | CutMux+Tree+Arb (kG) | 2:4 Sparse (kG) | Added Area (mm²) | Array OH % | Tile OH % |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `16x16 16x(4x4) Uniform INT4` | 83.8 | 139.9 | 0.0 | 0.0358 | 9.64% | **4.17%** |
| `16x16 16x(4x4) Unified LUT (INT4/NF4/MXFP4)` | 110.5 | 139.9 | 0.0 | 0.0401 | 10.80% | **4.67%** |
| `16x16 16x(4x4) Unified LUT + 2:4 Sparse` | 110.5 | 139.9 | 148.5 | 0.0638 | 17.20% | 7.44% |
| `32x32 16x(8x8) Unified LUT (INT4/NF4/MXFP4)` | 221.1 | 261.9 | 0.0 | 0.0773 | 5.20% | **3.14%** |
| `32x32 16x(8x8) Unified LUT + 2:4 Sparse` | 221.1 | 261.9 | 593.9 | 0.1723 | 11.60% | 7.01% |

---

## Bit-Exact Software Parity Test Status (`test_dequant_parity.py`)

**7/7 PASS (100%)**:
1. `test_int4_nibble_pack_unpack_exact`: Signed INT4 `[-8..7]` nibble packing bit-exact round-trip.
2. `test_bit_exact_integer_valued_parity_all_partitions`: **0-ULP bit-identical** output across `16x16`, `4x(8x8)`, `16x(4x4)`, `32x32`, `16x(8x8)`, and `64x(4x4)`.
3. `test_unified_lut_mxfp4_and_nf4_bit_exact_parity`: Bit-exact unified 16-entry LUT unpack parity for OCP MXFP4 (E2M1+E8M0, $G=32$) and NF4 ($G=64$) + sub-array GEMV (`< 2e-5` max abs diff).
4. `test_fp16_and_bf16_scaled_llm_shapes`: FP16 & BF16 RNE parity across $G\in\{32,64,128\}$ and scaled Llama-3-8B/Gemma-2-2B shapes.
5. `test_non_multiple_dimensions_and_asymmetric_zp`: Edge-tile zero-padding (`19x27`, `65x33`) + asymmetric zero-point INT4.
6. `test_xor_swizzle_bank_bijection`: Verified XOR-swizzled bank mapping is a conflict-free bijection across all phases.
7. `test_pathway_c_os_ksplit_and_2_4_sparse_parity`: Verified K-Split OS == WS Sub-Array and 2:4 Sparse+INT4 structural sparsity (`<= 2` non-zeros per 4) + compressed parity.

---

## Recommended Winning Architecture & Next Steps (Loop 3)

**Recommended Configuration:** **1-Stage Pipelined Unified LUT (INT4/NF4/MXFP4) + XOR-Swizzled Adaptive WS Sub-Arrays** (`16x(4x4)` on $16\times 16$, `16x(8x8)` on $32\times 32$, dynamically switching $d^*(T) \in \{4, 8, 16, 32\}$). It achieves `3.26x–3.99x` decode & speculative-verification speedup, `0.0%` clock drop on prefill, `+2.48 to +3.75 dB` outlier SQNR over uniform INT4, `0.0%` SRAM bank-conflict stalls, and `3.14%–4.67%` total-tile area overhead — while avoiding the $T \ge 2$ collapse of K-Split OS and the post-training accuracy cliff of 2:4 sparsity.

**Loop 3 Targets:**
1. Synthesize `ReconfigurableGemminiMesh` inside Chipyard/OpenROAD (ASAP7/Sky130) with HardFloat `MulRecFN` / `AddRecFN` to validate our `95.5 FO4` Stage-2 timing and `3.14%–4.67%` tile area post-P&R.
2. Add online Walsh–Hadamard rotation (`O(d log d)` vector unit before the array) to boost OCP MXFP4 E8M0 SQNR on outlier-heavy weights above `18+ dB` while retaining its `39%` lower dequantization energy.
