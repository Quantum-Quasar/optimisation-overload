# T-MAC / BitNet 1.58-bit & INT2/INT4 LUT-Based GEMV vs. Dequant-FMA Roofline

Compiled C++20 SIMD (`AVX-512BW` / `AVX2` + `FMA` + `AVX-512 VNNI`) microkernel study and analytical roofline model for **T-MAC bit-serial lookup-table (LUT) GEMV** across 1-bit, 1.58-bit ternary, INT2, and INT4 weights versus Dequant-then-FMA and 2D-tiled Dequant-VNNI/AMX/Tensor-Core GEMM.

## Files
- `tmac_kernels.hpp`: Header-only C++20 SIMD library implementing:
  - Scalar / FP32 SIMD reference GEMV (`gemm_int32_scalar`, `gemm_fp32_simd`).
  - Dequant-then-FMA GEMV for 1-bit, 1.58-bit ternary, INT2, and INT4 (`dequant_fma_*_batched`).
  - 2D-tiled Dequant-to-INT8 AVX-512 VNNI GEMM (`dequant_vnni_gemm_batched`).
  - T-MAC Bit-Serial Transposed Split-Byte INT16 LUT GEMV (`tmac_lut_i16_exec_prebuilt`, exact INT32, `BM=128` AVX-512BW / `BM=64` AVX2) and Fast Single-Byte INT8 LUT (`tmac_lut_i8_exec_prebuilt`).
  - Dead-end baselines: un-transposed row-major 1-bit LUT, 8-bit 256-entry direct LUT, and 1.58-bit Base-3 (5 trits/byte) unpack-FMA + 243-entry gather LUT.
- `tmac_bench.cpp`: Deterministic parity verifier (`--mode parity`) and microbenchmark / batch-sweep driver (`--mode bench`).
- `roofline_analysis.py`: Analytical L1d capacity, LUT table-explosion, and batch-size crossover ($B^*$) model for Xeon AVX-512 VNNI, Xeon AMX-INT8, and NVIDIA H100 SXM5 Tensor Cores.
- `verify.py`: Fast (`<15s`), deterministic verification suite (compiles into a temporary directory so zero raw ELF binaries remain in the repo).
- `claim.json`: Machine-readable verification contract.

## Quick Verification & Benchmarking
```bash
# Deterministic parity + roofline verification (<15s, leaves zero binaries in repo)
python3 verify.py

# Analytical roofline & LUT table-explosion report
python3 roofline_analysis.py

# Optional: full microbenchmark & batch sweep in /tmp
g++ -O3 -march=native -std=c++20 -Wall -Wextra -Wno-maybe-uninitialized tmac_bench.cpp -o /tmp/tmac_bench
/tmp/tmac_bench --mode bench && rm -f /tmp/tmac_bench
```

## Verified Results (Intel Xeon Platinum 8481C, 1-Core `AVX-512BW+FMA+VNNI`, `L1d = 48 KiB`)

### 1. Exactness & Parity (`20/20` LLM Shapes PASS)
Tested across `{(2048,2048), (4096,4096), (4096,11008), (11008,4096), (8192,8192)}` × `{1-bit, 1.58-bit ternary, INT2, INT4}`:
- **T-MAC Exact Split-Byte INT16 LUT:** `0` exact integer error across all 20/20 cases; `max_abs_err_vs_fp32 <= 8.583e-6` (`< 1e-4`).
- **Dequant-then-FMA:** `max_deq_fma_err = 0.0` across all 20/20 cases.
- **2D-Tiled Dequant-VNNI GEMM & VNNI INT8:** `0` exact integer error.
- **Fast Single-Byte INT8 LUT:** `>= 34.16 dB` SQNR vs FP32, and slower than exact Split-Byte INT16 at `B=1` due to `lrintf` float-quantization LUT build overhead (`~40 µs` vs `~10.6 µs`).

### 2. Single-Token Decode (`B=1`) Latency & Speedup
| Shape ($M \times K$) | Format | FP32 SIMD (µs) | Deq-FMA (µs) | T-MAC Split-I16 (µs) | Speedup vs Deq-FMA | Speedup vs FP32 SIMD |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `4096×4096` | `1bit` | 4344.41 | 1408.49 | **106.92** | **13.17×** | **40.63×** |
| `4096×4096` | `ternary_1.58b` | 4344.41 | 1328.89 | **228.26** | **5.82×** | **19.03×** |
| `4096×4096` | `int2` | 4344.41 | 1283.34 | **222.38** | **5.77×** | **19.54×** |
| `4096×4096` | `int4` | 4344.41 | 1406.40 | **428.35** | **3.28×** | **10.14×** |
| `4096×11008` | `1bit` | 16130.28 | 3666.04 | **313.31** | **11.70×** | **51.48×** |
| `4096×11008` | `ternary_1.58b` | 16130.28 | 3687.12 | **654.45** | **5.63×** | **24.65×** |
| `11008×4096` | `1bit` | 16713.98 | 3845.92 | **307.07** | **12.52×** | **54.43×** |
| `11008×4096` | `ternary_1.58b` | 16713.98 | 3568.81 | **604.59** | **5.90×** | **27.65×** |

LUT build cost at `K=4096` is `~10.4–11.0 µs`, amortizing to just **`1.71%`** (`ternary_1.58b`) to **`3.46%`** (`1bit`) of total runtime at `M=11008`.

### 3. Batch-Size Crossover ($4096 \times 4096$, Measured & Roofline)
- **Measured on Xeon AVX-512 (INT4 T-MAC Split-I16 vs 2D-Tiled Dequant-VNNI GEMM):**
  - `B=1`: `465.22 µs` vs `6467.25 µs` (T-MAC `13.90×` faster).
  - `B=16`: `6968.95 µs` vs `8367.79 µs` (T-MAC `1.20×` faster).
  - `B=32`: **Regime inversion** — VNNI `10539.31 µs` beats T-MAC `14225.20 µs` by **`1.35×`** (and `1.78×` at `B=64`: `15890.39 µs` vs `28303.72 µs`).
- **Analytical Roofline (`roofline_analysis.py`):** On 2D matrix engines (`Xeon AMX-INT8` and `NVIDIA H100 SXM5 TC-INT8`), crossover collapses to **`B* = 2–3`** because LUT-GEMV scales linearly in $B$ (`32 KiB/token` spills 48 KiB L1d at `B >= 2`) while 2D systolic/TC GEMM amortizes weight dequantization across the entire batch.

### 4. Verified Dead Ends (`[NOT PROMISING]`)
1. **Un-transposed Row-Major Weight Packing (1-bit):** `1444.22 µs` vs Transposed T-MAC `94.89 µs` (**`15.22×` slowdown**) due to scattered per-row nibble extraction.
2. **8-Bit / FP8 Direct 256-Entry LUT:** `47327.82 µs` vs AVX-512 VNNI INT8 `703.34 µs` (**`67.29×` slowdown**); `4 MiB` table exceeds 16-entry `vpshufb` register width and spills both 48 KiB L1d and 2 MiB L2.
3. **High-Batch LUT-GEMV (`B >= 16–32` VNNI, `B >= 2–3` AMX/H100 TC):** Linear $O(B)$ LUT scaling and L1d thrashing lose to 2D-tiled Dequant-GEMM (`1.35×–1.78×` slower on VNNI at `B=32–64`, `17×–65×` slower on AMX/TC).
4. **1.58-bit Base-3 Packing (5 trits/byte):** Unpack-FMA (`11064.72 µs`, **`51.25×` slowdown**) and 243-entry gather LUT (`2187.92 µs`, **`10.13×` slowdown**, `777.41 KiB` L1d spill) both lose decisively to 2-bit bit-serial T-MAC (`215.90 µs`).
