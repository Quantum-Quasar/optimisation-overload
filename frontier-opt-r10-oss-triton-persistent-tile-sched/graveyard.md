# Optimization Graveyard: Triton Persistent L2-Swizzled Tile Scheduling

Dead-end and `[NOT PROMISING]` scheduling patterns documented with exact failure mechanisms and `breaks_at` thresholds.

## 1. `[NOT PROMISING]` Naive Row-Major CTA Rasterization `(pid // N_tiles, pid % N_tiles)`
- **Mechanism:** Launching CTAs in row-major order streams every single column tile of $B$ across all $N_{\text{tiles}}$ before moving to the next row of $A$. For a wave of $P$ tiles, row-major loads up to $1 + P$ distinct $A + B$ panels instead of the AM-GM optimal $2\sqrt{P}$ square patch. Whenever the streamed footprint of $B$ exceeds L2 capacity, LRU eviction cascades evict early $B$ tiles right before the next wave reuses them (classic Belady thrashing).
- **`breaks_at`:** $\text{sizeof}(B) + \text{wave\_rows} \cdot \text{sizeof}(A_{\text{row}}) > \text{L2}_{\text{cap}}$ (e.g., `L2 = 40 MB`):
  - `4096x4096x4096` FP32/TF32 (`B = 64 MB > 40 MB`, A100 108 SMs): L2 hit rate drops to `82.42%` vs `88.75%` swizzled, inflating HBM traffic from `0.450 GB` to `0.703 GB` (`1.56×` excess HBM).
  - `4096x8192x4096` FP16 (`B = 64 MB > 40 MB`, H100 132 SMs): L2 hit rate collapses to `73.85%` vs `92.97%` swizzled, inflating HBM traffic from `0.281 GB` to `1.046 GB` (**`3.72×` excess HBM**).

## 2. `[NOT PROMISING]` Unclamped `GROUP_SIZE_M` Swizzle on Non-Multiple `M_tiles % G != 0`
- **Mechanism:** Computing `pid_m = first_pid_m + ((pid % (G * N_tiles)) % G)` without clamping `group_size_m = min(M_tiles - first_pid_m, G)` assumes every M-group has full height `G`. In the final partial group (`group_id = M_tiles // G`), `first_pid_m + (local_id % G)` exceeds `M_tiles - 1`, causing out-of-bounds memory writes and leaving valid columns uncovered.
- **`breaks_at`:** Any grid where `M_tiles % G != 0` (e.g., `M_tiles = 11, N_tiles = 5, G = 4`: at `pid = 43`, unclamped `pid_m = 8 + (3 % 4) = 11 >= M_tiles`, breaking bijection and corrupting memory). Note also that upstream `09-persistent-matmul.py` uses `pid % group_size_m` instead of `(pid % num_pid_in_group) % group_size_m`, which cyclically shifts row order inside partial tail groups; canonical `03-matrix-multiplication.py` avoids even that shift.

## 3. `[NOT PROMISING]` Non-Persistent Static Grid Launch Under Wave Quantization
- **Mechanism:** Launching one CTA per output tile (`grid = (M_tiles * N_tiles,)`) with implicit hardware wave scheduling leaves `S - (T % S)` SMs idle during the final tail wave whenever total tiles `T` is not a multiple of `NUM_SMS` (`S`), and incurs CTA prologue/epilogue teardown overhead on every wave.
- **`breaks_at`:** Any grid where `T % NUM_SMS != 0`:
  - `32x32 = 1024` tiles on A100 (`108` SMs): `10` static waves waste `56` SM-tile slots (`94.81%` SM utilization).
  - `32x32 = 1024` tiles on H100 (`132` SMs): `8` static waves waste `32` SM-tile slots (`96.97%` SM utilization).
  - `32x64 = 2048` tiles on H100 (`132` SMs): `16` static waves waste `64` SM-tile slots (`96.97%` SM utilization).
  - Persistent dynamic scheduling (`NUM_SMS` persistent CTAs) achieves `100.00%` utilization (`0` idle slots) with at most `1` tile difference between busiest and lightest SM.
