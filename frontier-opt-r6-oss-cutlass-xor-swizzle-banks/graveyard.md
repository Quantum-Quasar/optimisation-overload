# Graveyard: Rejected & Failed Shared-Memory Bank Layout Designs

Every entry below was evaluated deterministically in `sim.py` on NVIDIA's 32-bank (`4B`/bank) shared-memory architecture and rejected with exact quantitative failure modes.

---

### 1. `[NOT PROMISING]` Naive Row-Major Shared-Memory Tile (`stride = 32`)
- **Idea:** Store a `32×32` FP32 tile contiguously in row-major order (`addr = (r * 32 + c) * 4`).
- **Why it failed:** Every row `r = 0..31` at fixed column `c` maps to the exact same bank `c % 32`, causing a worst-case **32-way bank conflict** on transposed/column-major MMA reads.
- **Quantitative failure mode (`sim.py`):**
  - **32×32 FP32:** `row = 1-way`, **`col = 32-way`** (**32x serialization penalty** vs CuTe `Swizzle<5,0,5>`).
  - **8×64 BF16 WGMMA:** **`col = 8-way`** (**8x serialization penalty** vs CuTe `Swizzle<3,3,3>`).

---

### 2. `[NOT PROMISING]` Classic `+1` Column Padding (`stride = 33`)
- **Idea:** Pad each 32-element row with 1 dummy column (`stride = 33`) so consecutive rows shift by 1 bank.
- **Why it failed:** Wastes SRAM capacity (`+3.125%` per tile, shrinking active CTA occupancy/pipeline stages on Hopper/Blackwell SMEM) AND breaks 128-bit (`float4` / `cp.async.cg` / `ldmatrix`) 16-byte alignment on `75%` of rows (Theorem 10: `33 % 4 != 0`).
- **Quantitative failure mode (`sim.py`, `32×32` FP32):**
  - **SRAM Footprint:** `4,224 B` (**+3.125%** waste vs `4,096 B` for XOR Swizzle).
  - **128-bit Row Alignment:** Only **`25.0%`** of rows are 16-byte aligned (rows `1, 2, 3, 5, 6, 7, ...` fault or split 128-bit vector loads).

---

### 3. `[NOT PROMISING]` Under-Swizzled Bit Mask (`Swizzle<2, 0, 5>`)
- **Idea:** XOR only 2 bits (`B = 2`) instead of all 5 bank bits (`B = 5`) on a `32×32` FP32 tile.
- **Why it failed:** Permuting only 2 bits spreads 32 rows across only $2^2 = 4$ distinct banks instead of 32, leaving an **8-way bank conflict** on every transposed column read.
- **Quantitative failure mode (`sim.py`, `32×32` FP32):**
  - **Column Access:** **`8-way` conflict** (`4.0x` speedup vs `32.0x` for full `Swizzle<5,0,5>`).

---

### 4. `[NOT PROMISING]` Overlapping-Mask Swizzle (`Swizzle<5, 0, 3>`, `|S| < B`)
- **Idea:** Violate CuTe's static invariant `abs(SShift) >= BBits` by shifting `YYY` by `S = 3 < B = 5` bits.
- **Why it failed:** Because `YYY` and `ZZZ` bitfields overlap, applying `apply(offset)` mutates bits inside `YYY`, destroying the self-inverse involution property (`swizzle(swizzle(x)) != x`) and leaving `4-way` bank conflicts!
- **Quantitative failure mode (`sim.py`, `32×32` FP32):**
  - **Involution:** **`False`** (breaks self-inverse address decoding!).
  - **Column Access:** **`4-way` conflict** (`8.0x` vs `32.0x` for valid `Swizzle<5,0,5>`).
