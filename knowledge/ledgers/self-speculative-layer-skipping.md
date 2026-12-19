# Ledger: Early-Exit / Layer-Skipping Self-Speculative Decoding vs EAGLE-3
- **Directory:** `self-speculative-layer-skipping/`
- **Audit Section(s):** `Wave 19 / Sec 4.5`
- **Verification Contract:** `python3 self-speculative-layer-skipping/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`SensSkip-KVSync` (Sensitivity-Weighted Middle-Layer Skip + Fused Verification KV Backfill + Dynamic Controller `d*(B)`)** | `[PROMISING]` | `1.65x` over 70B FP8 AR at `B=1` (`77.0` vs `46.7 tok/s`, `g=3, s=0.75, alpha=0.787`) and `3.7x` faster than Naive Uniform Skip (`0.45x`) with **`+0.0 GB`** extra weights (`2.0x` max batch on single 80 GB H100 vs EAGLE-3: `12` vs `6` at 4K ctx), **`0.000`** KV-drift TVD over 32 steps, and zero high-batch inversion (`1.29x` at `B=128`, `1.18x` at `B=256`). | Exact (`TVD(p_spec, p_target) <= 1.3e-16`; `0` missing KV layers, `0.000` 32-step drift) | Best zero-extra-weight drop-in accelerator under tight HBM; trails EAGLE-3 latency when HBM headroom is unconstrained. |
| **`EAGLE-3` External Draft Head (`+3.8 GB` HBM Weights)** | `[MIXED]` | Highest per-batch latency speedup when HBM is unconstrained (`3.60x` at `B=1`, `167.8 tok/s`, `alpha=0.895`; `1.88x` at `B=128`), but adds `+3.8 GB` draft weights, halving single-H100 80 GB max batch concurrency (`12 -> 6` sequences at 4K context). | Exact (`TVD(p_spec, p_target) <= 1.8e-16`) | Memory-capacity penalty under tight 70B FP8 single-GPU serving; requires separate draft-head training & weight hosting. |
| **Autoregressive Decode Baseline (70B FP8, `L=80`)** | `[MIXED]` | Exact baseline (`46.7 tok/s` at `B=1`, `2680.1 tok/s` at `B=128`, `+0.0 GB` extra weights, `12` max batch on 80 GB H100), but leaves `1.18x..1.65x` free zero-weight speedup on the table across `B=1..256`. | Exact (`TVD = 0.0`) | Memory-bandwidth bound at low-to-medium batch sizes (`B < 128`). |
| **Skipping First/Last 4 Boundary Layers & Naive Uniform Layer Skipping** | `[NOT PROMISING]` | Skipping 1 boundary layer/end (`{0, 79}`) drops `alpha` to `0.536`; skipping first/last 4 layers (`{0..3, 76..79}`) collapses `alpha` to `0.247` (`0.24x` speedup). Naive Uniform Skip (`s=0.50`) collapses `alpha` to `0.361`, causing severe speedup inversion (`0.45x` at `B=1`, `0.33x` at `B=128`). | Exact rejection sampling (`TVD <= 1.4e-16`); catastrophic acceptance collapse | Breaks immediately upon skipping `>= 1` boundary layer in `{0..3} U {76..79}`. |
| **Dropping Verification KV Backfill for Skipped Layers** | `[NOT PROMISING]` | Omitting KV backfill for 40 skipped layers (`s=0.50`) leaves `40` missing/stale KV layers per accepted token, breaking silent target-distribution `TVD > 0.10` at **step 2** (`TVD = 0.105`) and reaching `TVD = 0.365` by step 32 (vs `0.000` with fused backfill). | **Inexact** (silent target-distribution corruption `TVD = 0.365` at step 32) | Breaks at `>= 2` decode steps; violates exactness contract even when rejection sampling is exact on corrupted logits. |
| **Static Layer-Skipping Depth (`g=5, s=0.55`) at High Batch (`B >= B*`)** | `[NOT PROMISING]` | Without dynamic controller `d*(B)`, verifying `B*(g+1)` tokens crosses into the compute-bound regime at exact batch crossover **`B* = 78`** (`0.998x < 1.0x`), inverting to `0.92x` at `B=128` (`2459.1` vs `2680.1 tok/s` AR) and `0.83x` at `B=256`. | Exact rejection sampling (`TVD <= 9.6e-17`); throughput regression | Breaks at `B >= B* = 78` on H100 FP8 (`1150 TFLOPS` effective). |

## Reusable Verified Primitives (For Other Problems)
- **`SensitivityMiddleSkipSchedule` (`self-speculative-layer-skipping/skip_policies.py`)**: Protects critical early (`0..3`) and late (`L-4..L-1`) boundary layers and selects the `k_skip` lowest-sensitivity interior layers, preserving `alpha = 0.787..0.841` at `s = 0.55..0.75` with `+0.0 GB` extra weights.
- **`FusedVerificationKVBackfill` (`self-speculative-layer-skipping/skip_policies.py`, `proofs.lean:kv_backfill_exactness_zero_missing`)**: Reuses the full-layer target verification pass to backfill KV entries for all skipped layers at `~0.06 ms` overhead, guaranteeing `0` missing KV layers and `0.000` multi-step target drift.
- **`DynamicSkipDepthController` (`self-speculative-layer-skipping/skip_policies.py`, `proofs.lean:dynamic_controller_eliminates_inversion`)**: Roofline-aware online `(gamma, s)` selector $d^*(B)$ with exact AR fallback (`gamma=0`) above $B^*$, guaranteeing `speedup >= 1.00x` across all batch sizes.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `regime_inversion`
  - **`strategy`:** Skipping critical early/late boundary layers (`{0..3} U {76..79}`) or applying naive uniform layer-skipping (`s=0.50`, skipping every 2nd layer across `0..79`) during self-speculative drafting.
  - **`breaks_at`:** Skipping `>= 1` boundary layer in `{0..3} U {76..79}` (`{0, 79}` drops `alpha` to `0.536`; skipping first/last 4 layers collapses `alpha` to `0.247` and speedup to `0.24x` at `B=1`); Naive Uniform Skip (`s=0.50`) collapses `alpha` to `0.361` and inverts speedup to `0.45x` at `B=1` (`20.8` vs `46.7 tok/s` AR) and `0.33x` at `B=128`.
  - **`salvage`:** Exact rejection sampling still preserves `TVD(p_spec, p_target) < 1e-13`, and middle layers (`6..73`) remain highly skippable (`s=0.75`, `alpha=0.787`) once the 4-layer boundaries are protected.
  - **`closeness`:** Revivable only with explicit early-exit fine-tuning / LayerSkip dropout training that teaches intermediate layers to predict logits directly, or by protecting boundary layers via `SensitivityMiddleSkipSchedule`.
- **`kind`:** `false_step`
  - **`strategy`:** Dropping KV-cache backfill for skipped layers during self-speculative verification (leaving skipped layers' KV slots zeroed/stale for accepted tokens across subsequent decode steps).
  - **`breaks_at`:** Decode step `>= 2` at `s=0.50` (`40` skipped layers), where silent target-distribution drift breaches `TVD = 0.105 > 0.10` and accumulates to `TVD = 0.365` by step 32 (Lean 4 Theorem 6 proves `steps * k_skip >= steps` permanently corrupted layer-token slots).
  - **`salvage`:** Because target verification already executes all `L=80` layers on the accepted prefix, fusing the KV write into verification (`FusedVerificationKVBackfill`) eliminates 100% of drift (`TVD = 0.000`) with zero extra forward pass.
  - **`closeness`:** Tolerable only for single-token / 1-step classification (`steps = 1`) where no subsequent decode step attends to the accepted token's KV entries.
- **`kind`:** `regime_inversion`
  - **`strategy`:** Static self-speculative draft depth (`g=5, s=0.55`) across all serving batch sizes without dynamic depth throttling.
  - **`breaks_at`:** Exact batch crossover `B >= B* = 78` on H100-SXM5 FP8 (`speedup = 0.998x < 1.0x`), inverting to `0.92x` at `B=128` (`2459.1` vs `2680.1 tok/s` AR) and `0.83x` at `B=256` (`2811.5` vs `3379.6 tok/s` AR) as `B*(g+1)` verification tokens saturate FP8 tensor cores.
  - **`salvage`:** The same sensitivity-weighted skip schedule delivers `1.25x` at `B=1` and `1.14x` at `B=32`, and pairing it with `DynamicSkipDepthController` (`d*(B)`) shifts `g=3 -> 2 -> 0` to hold `1.29x` at `B=128` and `1.18x` at `B=256`.
  - **`closeness`:** Holds without a dynamic controller only in strictly memory-bandwidth-bound low-batch serving (`B < 78`) or on hardware with significantly higher compute-to-bandwidth ridge points.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Combine `SensSkip-KVSync` with `LayerSkip`-style lightweight LoRA early-exit adapters (`< 0.1 GB`) to push `s=0.75` acceptance rate from `0.787` toward `0.86+` without paying EAGLE-3's `+3.8 GB` weight penalty.
- [ ] Compose `SensSkip-KVSync` with `speculative-kv-cache-eviction` (`SharedEvict-SpecKV`) to verify zero-weight self-speculation + compressed KV caches at `128K..256K` context.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.5:** `[Empirical Note — Promising]` `SensSkip-KVSync` (sensitivity-weighted middle-layer skipping + fused verification KV backfill + dynamic skip-depth controller `d*(B)`) achieves `1.65x` over 70B FP8 AR at `B=1` (`77.0` vs `46.7 tok/s`) with **`+0.0 GB`** extra weights (`2.0x` single-H100 80 GB max batch concurrency vs EAGLE-3's `+3.8 GB`: `12` vs `6` at 4K ctx), `0.000` 32-step KV-drift TVD, and zero high-batch inversion (`1.29x` at `B=128`; 8 Lean 4 `Init` theorems verified).
- **Section 4.5:** `[Empirical Note — Not Promising / Falsified]` Skipping boundary layers (`{0..3, 76..79}` collapses `alpha` to `0.247`, Naive Uniform `s=0.50` inverts to `0.45x`), omitting KV backfill for skipped layers (`breaks_at` step 2, `TVD = 0.365` by step 32), and static `g=5` self-speculation at high batch (`breaks_at B* = 78`, `0.83x..0.92x` inversion at `B=128..256`) all fail.
