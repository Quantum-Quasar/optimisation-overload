# Graveyard of Failed & Rejected MoE Dispatch Designs (`MegaBlocks BSR dMoE`)

Each rejected design below was quantitatively evaluated in `sim.py` under Zipfian routing (`alpha = 1.1`, `E = 64`, `top-2`, `B = 128`) and formally bounded in `proofs.lean`.

## 1. Fixed-Capacity MoE with `CF = 1.0` (`fixed_cap_1.0`, GShard/Switch Baseline)
- **Failure Mode:** Severe token dropping and output corruption whenever routing deviates from exact uniformity.
- **Exact Quantitative Breakpoint (`breaks_at`):** Breaks immediately whenever ANY expert receives `n_e > ceil(N * k / E)` (Theorem `fixed_capacity_drops_when_skewed`).
- **Measured Failure Metrics:**
  - Parity test (`N=512, E=8, k=2`): drops **`49.6%`** of routed tokens (`508 / 1024`), causing max abs output error **`3.42`** (completely corrupting forward outputs & gradients) while simultaneously wasting **`49.6%`** of allocated slots in zero-padding!
  - Large-scale sweep (`N=131K, E=64, k=2, Zipf 1.1`): drops **`87.8%`** of tokens!

## 2. Over-Provisioned Fixed-Capacity MoE with `CF = 2.0` (`fixed_cap_2.0`)
- **Failure Mode:** Linear $O(N \cdot k)$ padding FLOP explosion that NEVER vanishes as batch/sequence size `N` grows, and STILL drops tokens on heavy-tail Zipfian hot experts.
- **Exact Quantitative Breakpoint (`breaks_at`):** Breaks for all `N * k > E * (B - 1) / (CF - 1)` (at `E=64, B=128, CF=2.0`, breaks for all `N * k > 8,128` tokens — i.e., `N > 4,064`).
- **Measured Failure Metrics:**
  - Parity test (`N=512, E=8, k=2`): still drops **`24.4%`** of tokens (`err = 3.39`) while wasting **`62.2%`** (`1,274` padded rows vs `160` for MegaBlocks BSR).
  - Large-scale sweep (`N=131K, E=64, k=2`): wastes **`89.9%`** of allocated slots (`1.98x` slower than MegaBlocks BSR) and still drops **`79.7%`** of tokens!
- **Formal Root Cause:** Theorems `fixed_capacity_high_cf_padding_explosion` and `bsr_strictly_beats_high_cf_padding`.

## 3. Naive Sequential Per-Expert Loop (`naive_expert_loop`)
- **Failure Mode:** Eliminates token drops and padding, but issues `2 * E` sequential GEMM kernel launches (`128` launches per layer at `E = 64`) and under-utilizes GPU SMs on small tail experts.
- **Exact Quantitative Breakpoint (`breaks_at`):** Breaks for all `E >= 8` (`2E` launches vs `2` grouped BSR launches; `1.07x–1.37x` slower across `N = 2K..131K`).
- **Formal Root Cause:** Theorem `bsr_launch_overhead_reduction` (`2 * (E - 1)` redundant launches per layer).

## 4. Oversized BSR Block Height (`B = 1024` vs Tensor Core `B = 128`)
- **Failure Mode:** Inflates the worst-case padding ceiling `E * (B - 1)` by `8x` (`65,472` rows vs `8,128` at `E = 64`), wasting `> 30%` FLOPs even at `N = 65K` without improving Tensor Core MMA utilization beyond `B = 128`.
- **Exact Quantitative Breakpoint (`breaks_at`):** Breaks whenever `B > 128` (exceeding H100 WGMMA tile height `128`), increasing padding linearly in `B - 1` (Theorem `bsr_total_padding_upper_bound`) for zero compute-efficiency gain.
