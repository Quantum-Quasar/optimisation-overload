# Graveyard: Rejected & Failed Strassen / Ozaki Hybrid GEMM Designs

Every entry below was evaluated deterministically in `sim.py` and rejected with exact quantitative failure modes.

---

### 1. `[NOT PROMISING]` Naive Full-Square Ozaki (`S^2 = 100` INT8 Slices Without Triangular Pruning)
- **Idea:** Multiply all $S^2 = 100$ slice pairs $(p, q)$ instead of pruning the lower triangle $p + q \ge S$.
- **Why it failed:** Computes 45 redundant sub-epsilon INT8 slice-GEMMs per base block (`1.82x` extra compute), completely erasing the INT8 TensorCore throughput advantage on GPUs with `INT8/FP64 <= 64x`.
- **Quantitative failure mode (`sim.py`, `N=16384, S=10`):**
  - **Blackwell-Infer-INT8 (`64x` ratio):** Drops to **`25.73 TFLOPS` (`0.58x` — 42% SLOWER than native FP64 `44.54 TFLOPS`!)**, vs `48.15 TFLOPS` (`1.08x`) for `Strassen-k2 + Ozaki-Tri`.
  - **L40S-INT8-Heavy:** Only `11.27 TFLOPS` (`1.16x`) vs `21.49 TFLOPS` (`2.22x`) for `Strassen-k2 + Ozaki-Tri` (`6,400` vs `2,695` slice-GEMMs).

---

### 2. `[NOT PROMISING]` Under-Sliced Ozaki-I (`S = 5`, `b = 6` bits/slice)
- **Idea:** Cut slice count to `S = 5` (`15` triangular slice-GEMMs) to maximize raw INT8 speed.
- **Why it failed:** `5 × 6 = 30` bits of mantissa coverage falls far short of IEEE-754 FP64's 53-bit significand, collapsing numerical accuracy by 7 orders of magnitude (worse than FP32!).
- **Quantitative failure mode (`sim.py`, `N=64, Strassen k=2`):**
  - **Max Abs Error:** **`1.064e-07`** (fails `<1e-13` FP64 parity by **1,150,000x** vs `9.237e-14` at `S=10`).

---

### 3. `[NOT PROMISING]` Applying Strassen-k2 Below the $O(N^2)$ Addition Crossover (`N < N*`)
- **Idea:** Run depth-2 Strassen-Winograd unconditionally at small/medium matrix dimensions (`N = 1024..4096`).
- **Why it failed:** By Theorem 10 (`hybrid_crossover_vs_standalone_ozaki`), Strassen-Winograd's 15 block additions incur $O(N^2)$ HBM read/write traffic that exceeds the $O(N^3)$ saved INT8 GEMM time whenever `W_add >= W_base` (`N < 12,288` on L40S; `N < 13,568` on Blackwell-Infer).
- **Quantitative failure mode (`sim.py`, `L40S-INT8-Heavy`):**
  - **N=1,024:** `Strassen-k2 + Ozaki-Tri` drops to **`5.20 TFLOPS` (`0.54x` vs Native FP64)** while `Standalone Ozaki-I Triangular` achieves **`14.61 TFLOPS` (`1.51x`)**.
  - **N=4,096:** `13.21 TFLOPS` vs `18.80 TFLOPS` for Standalone Ozaki-I Triangular (flips cleanly above `N* = 12,288`, reaching `21.49` vs `20.26 TFLOPS` at `N=16,384`).

---

### 4. `[NOT PROMISING]` Standalone Strassen-Winograd on Native FP64 TensorCores
- **Idea:** Use Strassen-Winograd (`k=2`) directly on native FP64 units without INT8 Ozaki emulation.
- **Why it failed:** Caps maximum asymptotic speedup at `64/49 = 1.306x` (realized `1.14x` at `N=16,384` after addition traffic) while leaving `99%` of the GPU's INT8 TensorCore silicon idle on INT8-heavy inference/workstation GPUs (`L40S`: `11.4` FP64 vs `1,466` INT8 TOPS).
- **Quantitative failure mode (`sim.py`, `L40S-INT8-Heavy, N=16384`):**
  - **Strassen-k2 (Native FP64):** `11.03 TFLOPS` (`797.32 ms`, `1.14x`) vs **`21.49 TFLOPS` (`409.38 ms`, `2.22x`)** for `Strassen-k2 + Ozaki-Tri`.
