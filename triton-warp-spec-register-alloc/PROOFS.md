# Mathematical Proofs & Lean 4.36.0 Verification Map (`triton-warp-spec-register-alloc/`)

Every theorem below is machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, `0 sorry`, `0` custom axioms) in `triton-warp-spec-register-alloc/proofs.lean` and verified via `/usr/bin/lean triton-warp-spec-register-alloc/proofs.lean`.

## Theorem 1 — Exact SM Register File Capacity (`sm_register_file_capacity_exact`)
Both Hopper SM90 and Blackwell SM100 provide $65{,}536 = 2{,}048 \times 32 = 512 \times 128$ 32-bit registers per Streaming Multiprocessor.

## Theorem 2 — Hopper SM90 168-Reg Occupancy Cliff (`hopper_168_reg_occupancy_cliff`)
For a 3-warpgroup (`384`-thread) persistent CTA (`H100-FA3-3WG`), `168` regs/thread fits ($384 \times 168 = 64{,}512 \le 65{,}536$), whereas the very next `8`-reg `setmaxnreg` step (`176` regs/thread) overflows ($384 \times 176 = 67{,}584 > 65{,}536$).

## Theorem 3 — Dead End D1 (`Uniform-MaxReg`) Strict 128-Reg Cap on 512 Threads (`uniform_512_threads_strict_cap_128`)
For any 512-thread CTA under uniform register allocation, $512 \cdot r \le 65{,}536 \implies r \le 128$. Any consumer role with chromatic number $\chi(G) > 128$ is mathematically forced to spill under uniform allocation.

## Theorem 4 — Warp Specialization Strictly Dominates Uniform Consumer Budget (`warp_spec_strictly_dominates_uniform_budget`)
Assigning `setmaxnreg` quotas `(40, 224)` on 384 threads ($128 \cdot 40 + 256 \cdot 224 = 62{,}464 \le 65{,}536$) and `(32, 168, 128)` on 512 threads ($128 \cdot 32 + 256 \cdot 168 + 128 \cdot 128 = 63{,}488 \le 65{,}536$) strictly expands consumer register capacity ($224 > 168$ and $168 > 128$) with zero spills.

## Theorem 5 — Exact Blackwell SM100 TMEM Capacity (`blackwell_tmem_total_bytes_exact`)
Blackwell SM100 Tensor Memory provides $128\text{ lanes} \times 512\text{ cols} \times 4\text{ bytes} = 262{,}144\text{ bytes} = 256\text{ KB}$ per SM.

## Theorem 6 — Exact 2-CTA Double-Buffered TMEM & RF Packing (`blackwell_2cta_exact_tmem_and_rf_packing`)
On `B200-FA4-Persistent` and `B200-MegaFuse-Decode`, `WS-ILP-ColorAlloc` and `CliffGuard-SpectralColor` achieve exact `100%` TMEM utilization ($2 \times 256 = 512$ cols) and exact `100%` RF utilization ($2 \times 32{,}768 = 65{,}536$ regs) at `2` CTAs/SM with `0` spills.

## Theorem 7 — TMEM Offloading Eliminates RF Spill (`tmem_offload_eliminates_rf_spill`)
Offloading $k$ MMA accumulator live ranges from RF to Blackwell TMEM lowers RF chromatic demand from $\chi$ to $\chi - k \le r_{\text{cap}}$, eliminating spills whenever $\chi \le r_{\text{cap}} + k$.

## Theorem 8 — Dead End D2 (`Force-2CTA-Cap`) Regime Inversion (`greedy_2cta_spill_regime_inversion`)
With `1.52×` 2-CTA latency-hiding gain, whenever spilling inflates tile cycles by $> 52\%$ ($100 \cdot T_{\text{spill}} > 52 \cdot T_{\text{base}}$), 1-CTA zero-spill throughput strictly exceeds 2-CTA spilling throughput ($152 \cdot T_{\text{base}} < 100 \cdot (T_{\text{base}} + T_{\text{spill}})$).

## Theorem 9 — Exact Chordal Coloring Zero-Spill Certificate (`chordal_coloring_zero_spill_iff`)
Because SSA live-range interference graphs are interval (chordal) graphs, $\chi(G) = \omega(G)$ is exact, and per-role spills $\max(0, \chi - r_{\text{alloc}}) = 0 \iff \chi \le r_{\text{alloc}}$.

## Theorem 10 — Dead End D3 (`Unaligned-TMEM-Pack`) Power-of-2 Fragmentation Cliff (`tmem_pow2_rounding_fragmentation_cliff`)
Requesting `300` TMEM columns (`150` accum regs $\times 2$ cols/reg) rounds up to `512` columns under `tcgen05` power-of-2 allocation granularity, stranding `212` columns (`41.4% > 41%` waste) and making `2` CTAs/SM impossible ($2 \times 512 > 512$), whereas tiling to `256` columns fits `2` CTAs/SM ($2 \times 256 \le 512$) with `0%` waste.
