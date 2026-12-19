# Graveyard of Failed & Rejected Causal Ring Attention Designs

Each rejected design below was quantitatively benchmarked in `sim.py` and formally bounded in `proofs.lean`.

## 1. Contiguous Sequence-Parallel Ring Attention (`contiguous_ring`)
- **Failure Mode:** Severe triangular load imbalance — rank `P - 1` executes nearly `2x` the cluster-average FLOPs while rank `0` sits idle on all `P - 1` off-diagonal ring steps.
- **Exact Quantitative Breakpoint (`breaks_at`):** Breaks at **`P = 2` GPUs** (`1.500x` imbalance, `33.3%` cluster compute wasted) and saturates toward `50%` wasted compute at scale.
- **Measured Failure Metrics:**
  - At `P = 8` (`N = 64K`): max/avg imbalance **`1.875x`**, max/min **`15.0x`**, **`46.7%`** of cluster Tensor Core FLOPs wasted (`44.90 ms` vs `23.95 ms`).
  - At `P = 64` (`N = 512K`): max/avg imbalance **`1.984x`**, max/min **`127.0x`**, **`49.6%`** of cluster compute wasted (`380.13 ms` vs `191.56 ms`).
- **Formal Root Cause:** Theorems `contiguous_max_to_min_imbalance_exact` (`(2P - 1) / 1`) and `contiguous_straggler_approaches_2x_avg`.

## 2. Fine-Grained Token-Striped Ring Attention (`stripe_flash_attn`, per-token modulo striping)
- **Failure Mode:** Destroys FlashAttention-2/3 tiled causal fast-path (`causal=True`) and forces per-block custom causal masks or lower SRAM tile utilization on every step.
- **Exact Quantitative Breakpoint (`breaks_at`):** Breaks whenever stripe granularity `< 128` tokens (below FlashAttention MMA tile height `Br = 128`), losing `~15–25%` kernel MFU and requiring a custom non-standard causal mask on every off-diagonal step.
- **Why Zig-Zag Wins:** Zig-Zag splits the sequence into only `2P` large contiguous chunks (length `c = N / (2P) = 4096` tokens at `8192` tokens/GPU), preserving **100% standard FlashAttention `causal=True` at `step == 0`** and **100% unmasked `causal=False` on every off-diagonal step (`step > 0`)**.

## 3. Naive Un-Spliced Zig-Zag (Running Full `2c x 2c` Masked Kernel on Every Step)
- **Failure Mode:** Computes and masks out half of every off-diagonal `2c x 2c` attention matrix instead of slicing `k0/v0` (`step <= rank`) or `q1` (`step > rank`).
- **Exact Quantitative Breakpoint (`breaks_at`):** Breaks at **`P = 2` GPUs** — doubles off-diagonal attention FLOPs from `2c^2` to `4c^2`, erasing the entire `2x` speedup of Zig-Zag Ring Attention!
- **Why Exact 3-Branch Dispatch Wins:** Slicing `k[:, :c], v[:, :c]` for `1 <= step <= rank` and `q[:, c:]` for `step > rank` (as in `zhuzilin/ring-flash-attention/ring_flash_attn/zigzag_ring_flash_attn.py` lines 67–80) guarantees zero wasted masked FLOPs and exact `2c^2` work per step on every rank.

## 4. Naive `exp(lse)` Online Softmax Merge Without Log-Space Stabilization
- **Failure Mode:** Computing `out = (exp(lse) * out + exp(block_lse) * block_out) / (exp(lse) + exp(block_lse))` overflows/underflows to `NaN` when logit magnitudes exceed FP16/BF16 or FP32 dynamic range.
- **Exact Quantitative Breakpoint (`breaks_at`):** Breaks at logit scale `|q · k| / sqrt(d) > 88.7` in FP32 (or `> 11.0` in FP16).
- **Why PR #34 `_update_out_and_lse` Wins:** Using `out = out - sigmoid(block_lse - lse) * (out - block_out)` and `lse = lse - logsigmoid(lse - block_lse)` (from `ring_flash_attn/utils.py`) stays finite and achieves **`< 1e-12`** FP64 parity even under `8x` amplified logits (`test_extreme_logit_scale_numerical_stability`).
