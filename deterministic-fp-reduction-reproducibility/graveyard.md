# Graveyard: Rejected / Failed Designs (`BitDet-FPReduce`)

Every rejected design below was empirically falsified in `sim.py` and formalized in `proofs.lean`.

## 1. Atomic-Add Nondeterministic FP32 Reduction (`atomic_add_nondet`)
- **Failure Mode:** Non-associative thread-schedule drift (`proofs.lean:fp_non_associativity_witness`) causing bitwise divergence and greedy decoding token flips.
- **Quantitative Threshold (`breaks_at`):** Across `16` random warp arrival schedules on ill-conditioned cancelling dot products (`K in {1024, 4096, 16384}`):
  - **`100.0%`** bitwise mismatch rate (`267,190–423,298` max ULP spread, `1.21e-03–1.77e-02` error vs FP64).
  - On the RLVR greedy decoding stress test (`40` trials, top-2 logit margin `5e-4`), **`100.0%`** of trials exhibit greedy token flips across schedules (vs **`0.0%`** for `BitDet-FPReduce`).
- **Salvage:** Fastest raw baseline (`4.93–6.21 us`), but unacceptable for bitwise-reproducible RLVR rollouts or deterministic inference auditing.

## 2. Naive Serial FP32 Reduction (`naive_serial_fp32`)
- **Failure Mode:** `O(K)` sequential dependency depth + `O(K * eps)` floating-point cancellation drift.
- **Quantitative Threshold (`breaks_at`):** At `B = 32, K = 16,384`:
  - Parallel span explodes **`1,170.3×`** (`16,384` sequential steps vs `14` balanced tree levels), pushing estimated kernel latency **`6.05×`** slower than `BitDet-FPReduce` (`40.79 us` vs `6.75 us`).
  - Despite being deterministic for a fixed order, sequential FP32 accumulation suffers **`1.90`** absolute cancellation error vs FP64 (`>2×10^8×` worse than `BitDet-FPReduce`'s `9.31e-09`).
- **Salvage:** Only viable for tiny `K <= 32` intra-warp loops.

## 3. Unscaled `int32` Fixed-Point Superaccumulator
- **Failure Mode:** Silent 32-bit signed two's-complement wraparound overflow on realistic LLM reduction lengths.
- **Quantitative Threshold (`breaks_at`):** With `2^20` fractional scaling (`int32` dynamic range `±2,048`), a `K = 4,096` reduction with mean `1.0` hits `4096 * 2^20 = 2^32`, wrapping silently around zero and producing **`4,096.0`** absolute error (`100%` corruption).
- **Salvage:** Switching to `int64` (`SUPERACC_SCALE = 2^28`, dynamic range `±3.4×10^{10}`) eliminates wraparound across all `K <= 10^5` while preserving `>28` fractional bits.

## 4. Batch-Dependent Dynamic Split-K (`split_k` auto-tuned by batch size `B`)
- **Failure Mode:** Breaks batch invariance (`B = 1` decode vs `B = 32` batched RLVR rollout).
- **Quantitative Threshold (`breaks_at`):** Auto-tuning `split_k = 64` at `B = 1` vs `split_k = 512` at `B = 32` in FP32 changes the parenthesization of partial sums, causing a **`16,384` ULP** (`100%` bitwise) mismatch between `B = 1` and `B = 32` on the exact same input vector.
- **Salvage:** Fixed-split FP32 (`batch_invariant_splitk`) fixes batch mismatch (`0.0%`), but still incurs `2.38e-01` FP32 cancellation error at `K = 16,384`; `BitDet-FPReduce`'s `int64` superaccumulator guarantees exact schedule AND split-K invariance (`proofs.lean:superacc_splitk_invariant`).
