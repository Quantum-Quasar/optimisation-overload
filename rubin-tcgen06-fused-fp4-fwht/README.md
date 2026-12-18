# `rubin-tcgen06-fused-fp4-fwht` — Hardware-Native Sub-4-Bit Asymmetric FP4/FP6 + Online Block-32 FWHT Inside `tcgen06` Tensor Core Pipelines

**Wave 25 (15-Loop Extension 1/15 — 2028+ Frontier #2)**

## Problem Statement

Prior labs (`fp4-hybrid-bwd-quant/`, `fp6-int3-weight-dequant-lut/`, `blackwell-tmem-megakernel/`) proved that sub-8-bit training and inference on Blackwell SM100 (`tcgen05`) hit three software-orchestrated walls:
1. **SIMT ALU & Register Overhead (`12%–24%`):** Running 2D Block-32 Rademacher-Hadamard (FWHT-32) rotation, SignBit-HyScale micro-exponent encoding, and Variance-Optimal Stochastic Rounding (VO-SR) in SIMT software consumes `224–256` ALU ops per 32-element block and serializes MMA issue slots (`18.5%–22%` GEMM overhead).
2. **FP6 Batch Crossover Cliff ($B^* = 104$):** Weight-only SplitPlane FP6-E3M2 dequantized to FP16 in SIMT registers hits Blackwell's `2×` lower FP16 Tensor Core ceiling past $B^* = 104$, losing strictly to native W8A8 FP8 at large batch sizes.
3. **TMEM Round-Trips:** Even with `tcgen05` TMEM eliminating register spills, SM100 cannot transform or decode sub-8-bit operands inline on the `TMEM -> MMA` datapath.

## Novel Micro-Architecture & Pareto Model

1. **`TCGen06-FusedHad-Datapath` (`datapath_sim.py`):** Places a pipelined ($\mathrm{II}=1$ cycle, $L=5$ stages) **5-stage radix-2 butterfly FWHT-32 unit** (`5 × 16 = 80` butterflies = `160` add/sub ops, `0` multipliers, `32` Rademacher sign-XOR gates), **native asymmetric FP4-E2M1 / SplitPlane FP6-E3M2 decode**, **SignBit-HyScale (`UE4M3`/`UE5M2`) 1-bit MSB mux**, **hardware VO-SR PRNG**, and a **1-bit `bypass_en` operand-path mux** directly on the `TMEM -> MMA` operand path.
2. **`TCGen06-Pareto-Model` (`pareto_model.py`):** Exact VLSI gate + Rent/Thompson shuffle-exchange wire-routing area model, power model, TMEM bandwidth multiplication, and cycle-accurate GEMM/training pipeline overlap comparing **Blackwell SM100 software-FWHT**, **Iso-SM100 `tcgen06`**, and **Rubin SM110 `tcgen06` + HBM4**.

## Headline Quantitative Results

### 1. Silicon Area, Power, and TFLOPS/mm² Pareto Frontier (Rubin 4.20 mm² SM, 4 TCs/SM)

| Hadamard $N$ | Stages | Butterflies / TC | Total Area / SM | SM Area Overhead | Power Overhead | `<2%` Budget? | Effective TFLOPS/mm² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `N = 16` | 4 | 32 | `27,776 um²` | `0.661%` (66 bps) | `0.496%` | Yes | `17.71` |
| **`N = 32` (`tcgen06`)** | **5** | **80** | **`53,696 um²`** | **`1.278%` (128 bps)** | **`0.997%`** | **Yes** | **`17.60`** |
| `N = 64` | 6 | 192 | `128,768 um²` | `3.066%` (307 bps) | `2.575%` | No | `17.29` |
| `N = 128` | 7 | 448 | `368,384 um²` | `8.771%` (877 bps) | `8.420%` | No | `16.39` |
| `N = 256` (Dead End D1) | 8 | 1,024 | `1,217,024 um²` | `28.977%` (2,898 bps) | `34.772%` | No (`14.5×` over) | `13.82` (`-21.5%`) |

### 2. Training GEMM Speedup & Asymmetric W6A4 Cliff Elimination (`8192 × 8192`)

| Benchmark / Architecture | SIMT Ops / Blk-32 | Latency | Speedup vs B200-SW / FP8 | Effective TFLOPS/mm² |
| :--- | :---: | :---: | :---: | :---: |
| **W4A4 Training (`M=4096`) — Blackwell SM100 SW-FWHT** | `224` (`18.5%` stall) | `89.474 us` | `1.000×` | `9.435` |
| **W4A4 Training (`M=4096`) — Iso-SM100 `tcgen06`** | **`0` (`100%` offload)** | **`75.693 us`** | **`1.182×`** | **`11.019` (`+16.78%`)** |
| **W4A4 Training (`M=4096`) — Rubin SM110 `tcgen06`** | **`0` (`100%` offload)** | **`45.896 us`** | **`1.950×`** | **`17.600` (`+86.53%`)** |
| **W6A4 Decode/Prefill (`B=256`) — Iso `tcgen06` vs SM100-W6SW** | `0` vs `64` | `9.401` vs `22.058 us` | **`2.346×`** (`1.237×` vs FP8) | Zero $B^*=104$ cliff |
| **W6A4 Prefill (`B=1024`) — Iso / Rubin `tcgen06` vs B200-FP8** | `0` vs `0` | `26.031` / `16.099` vs `38.446 us` | **`1.477×` / `2.388×`** | Strictly beats FP8 $\forall B \ge 1$ |

### 3. Falsified Dead Ends

- **D1 (`N=256` Fused Hadamard):** `12.8×` butterfly blowup (`1,024` vs `80`) and super-linear wire congestion explode SM area to `28.977%` (`14.5×` over `<2%` budget), cutting TFLOPS/mm² by `-21.5%`.
- **D2 (Dropping VO-SR on Backward FP4-MMA):** RTNE zeroes sub-LSB backward gradients (`|g| < 0.25·s`), causing `27.51×` worse small-subspace MSE stagnation (`0.013746` vs `0.000500` VO-SR and `0.000297` BF16).
- **D3 (Hardwiring UE4M3-Only Micro-Exponents):** Re-triggers Guardrail C9 on 9-decade backward gradients (`42.48%` underflow, `0.00 dB` small-row SQNR vs `0.00%` underflow and `16.52 dB` SQNR for SignBit-HyScale).
- **D4 (Omitting Dynamic `bypass_en` Mux):** Wastes `75%`/`50%`/`25%` MMA compute (`4×`/`2×`/`1.33×` TMEM bloat) via zero-padding on $K \in \{8, 16, 24\}$, or corrupts packed rows to `-2.80..-3.01 dB` SQNR (vs `17.30..17.67 dB` with the `0.037%`-area bypass mux).

## Exact Reproduction Commands

```bash
/usr/bin/lean rubin-tcgen06-fused-fp4-fwht/proofs.lean
python3 rubin-tcgen06-fused-fp4-fwht/verify.py
pytest -q rubin-tcgen06-fused-fp4-fwht/
```
