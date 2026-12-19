# Ledger: In-Network SHARP v4 FP8/BF16 AllReduce with Block-Exponent Alignment & Shadow-Tree Failover
- **Directory:** `sharp-in-network-fp8-allreduce/`
- **Audit Section(s):** `Wave 29 — In-Network SHARP v4 FP8/BF16 AllReduce & Exact Associativity at 64K-GPU Scale`
- **Verification Contract:** `python3 sharp-in-network-fp8-allreduce/verify.py` (`PASS`)
- **Last Updated:** Wave 29 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`SHARP-BEA-Exact`** (Two-Phase Block-Exponent Aligned 48-Bit Integer Super-Accumulator In-Switch AllReduce) | `[PROMISING]` | `0` int64 / `0.0` BF16 permutation variance across radix-16 & radix-4 at `N=4096`; `2.95e-6` grid relL2 (`1.21e-3` BF16 out: **`115.8x`** better than F1, **`21.4x`** better than F2); **`1.94x`** / **`7.76x`** less egress wire traffic than FP8 / FP32 Ring at 64K GPUs | **Yes** (`0` ULP drift; certified error bound $\le \frac{N}{2} 2^{E_{\max}-Q}$; 10 Lean 4 theorems) | Breaks if per-block dynamic range span $E_{\max} - E_{\min} > Q = 20$ (sub-floor underflow) or $N \cdot m_{\max} \ge 2^{27}$ |
| **`SHARP-DualTree-ShadowFailover`** (Dual-Disjoint-Rail Straggler-Tolerant Tree Failover with Local Subtree Bypass) | `[PROMISING]` | 64K-GPU healthy **`1.464 ms`** (`8` vs `131,070` Ring hops, **`270.56x`** faster than FP8 Ring); under 5% stragglers + 1% link flaps: **`1.606 ms`** p99 (**`8.40x`** vs F3) & **`1.611 ms`** max (**`255.21x`** vs F3) with bit-identical output | **Yes** (strict associativity preserves exact bit-identical sum across primary & shadow trees) | Breaks only under simultaneous correlated failures on both disjoint rail trees for the same subtree |
| **`Naive-InSwitch-FP8-Tree`** (F1) | `[NOT PROMISING]` | `14.05%` (`0.1405`) relL2 error (`115.8x` worse) and `32.0` permutation max diff at `N=4096` ($\pm 12\sigma$ outliers) | No (3-bit mantissa swamping & `448.0` saturation) | Swamps any $g \le S / 16$ (`fp8_swamping_counterexample`) |
| **`Unaligned-BF16-Tree-AllReduce`** (F2) | `[NOT PROMISING]` | `2.60%` (`0.0260`) relL2 error (`21.4x` worse) and `3.5` permutation max diff at `N=4096` ($\pm 12\sigma$ outliers) | No (7-bit mantissa swamping & non-associative rounding) | Swamps any $g \le S / 256$ and violates bitwise determinism across tree shapes |
| **`Static-SingleTree-SHARP-Teardown`** (F3) | `[NOT PROMISING]` | `13.492 ms` p99 (`8.40x` worse) and `411.022 ms` max (`255.21x` worse) under 5% straggler / 1% link flap | N/A (global barrier stall) | 15 ms global 64K-GPU teardown + 131,070-hop software Ring fallback (`shadow_failover_beats_global_teardown`) |

## Reusable Verified Primitives (For Other Problems)
- **`sharp_bea_exact_allreduce` (`sharp-in-network-fp8-allreduce/simulator.py`)**: Two-phase MXFP8 micro-block ($B=32$) max-exponent alignment + 48-bit signed integer super-accumulator tree reducer with certified elementwise error bound and `0` ULP permutation invariance.
- **`aligned_tree_permutation_invariance` & `aligned_quantization_error_linear_bound` (`sharp-in-network-fp8-allreduce/proofs.lean`)**: Machine-checked Lean 4.36.0 proofs of exact tree-order invariance and linear error accumulation for fixed-point super-accumulator collectives.
- **`sharp_bea_wire_traffic_beats_fp8_ring` & `shadow_failover_beats_global_teardown` (`sharp-in-network-fp8-allreduce/proofs.lean`)**: Machine-checked bandwidth and tail-latency dominance certificates for dual-rail in-network reductions at 64K-GPU scale.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Direct in-switch FP8 E4M3 tree reduction (`Naive-InSwitch-FP8-Tree`) without block-exponent alignment or wide integer accumulators.
  - **`breaks_at`:** `N >= 64` under $\pm 12\sigma$ outlier channels; reaches `14.05%` relative L2 error and `32.0` permutation divergence at `N=4096` once partial sums hit $S \ge 16 g$ or saturate `448.0`.
  - **`salvage`:** FP8 E4M3 remains viable strictly as the *wire serialization format* when paired with Phase-1 block-exponent alignment and 48-bit switch integer accumulation (`SHARP-BEA-Exact`).
  - **`closeness`:** Only accurate for tiny $N \le 8$ with bounded uniform distributions ($\sigma < 1.0$) and zero outliers.
- **`kind`:** `counterexample`
  - **`strategy`:** Direct in-switch BF16 tree reduction (`Unaligned-BF16-Tree-AllReduce`) without fixed-point super-accumulators.
  - **`breaks_at`:** `N >= 1024` under $\pm 12\sigma$ outlier channels; reaches `2.60%` relative L2 error and `3.5` permutation divergence at `N=4096` due to 7-bit mantissa swamping ($S \ge 256 g$) and non-associativity.
  - **`salvage`:** BF16 is ideal as the final dequantized output format after aligned 48-bit integer reduction (`1.21e-3` relL2, `0.0` permutation diff).
  - **`closeness`:** Requires `N <= 128` without outlier channels or relaxed non-deterministic training tolerances.
- **`kind`:** `hardware_wall`
  - **`strategy`:** Static single-tree SHARP without shadow-rail failover (`Static-SingleTree-SHARP-Teardown`), falling back to software Ring-AllReduce after global teardown on link flaps.
  - **`breaks_at`:** Single switch straggler (`12 ms`) or `1%` link flap at 64K GPUs triggers `13.492 ms` p99 and `411.022 ms` max collective latency (`15 ms` teardown + `131,070`-hop Ring fallback).
  - **`salvage`:** Healthy single-tree SHARP latency (`1.464 ms`) is optimal when paired with a pre-warmed disjoint shadow rail tree and local subtree bypass (`SHARP-DualTree-ShadowFailover`).
  - **`closeness`:** Viable only on small `<256`-GPU clusters where link-flap rates are negligible and Ring hop count is $<512$.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `SHARP-BEA-Exact` to hierarchical hybrid FP4/MXFP4 wire encoding with Hadamard rotation before Phase-1 exponent alignment.
- [ ] Compose `SHARP-DualTree-ShadowFailover` with `zero-bubble-dualpipe-fp4-pp/` for 64K-GPU end-to-end training step overlap.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 29 (In-Network SHARP v4 FP8/BF16 AllReduce):** `[Empirical Note — Promising]` `SHARP-BEA-Exact` + `SHARP-DualTree-ShadowFailover` delivers bit-exact associative in-switch reduction (`0` int64 / `0.0` BF16 permutation variance at `N=4096`, `2.95e-6` grid relL2, `1.94x`/`7.76x` wire traffic savings vs FP8/FP32 Ring) and `1.606 ms` p99 / `1.611 ms` max 64K-GPU failover latency (`8.40x`/`255.21x` faster than static teardown; 10 Lean 4 theorems verified). `[Empirical Note — Not Promising]` Direct FP8 (`14.05%` relL2, `32.0` perm diff) and unaligned BF16 (`2.60%` relL2, `3.5` perm diff) trees fail under $\pm 12\sigma$ outliers, and static single-tree SHARP stalls to `411.0 ms` max on 1% link flaps.
