# Deterministic Floating-Point Replay & Batch-Invariant GEMM

Bitwise-reproducible GPU reduction and batch-invariant GEMM scheduling (fixed split-K binary tree + two-level Kulisch block superaccumulator) eliminating nondeterministic training divergence and evaluation drift.

## Pathways Evaluated
1. **Novel Algorithm 1 — `Fixed-SplitK-Binary-Tree-GEMM` (`[PROMISING]`):** Fixes `k_tile` independent of batch size `B` and SM count and merges partial sums with a canonical binary reduction tree (`0` ULP drift across runs and batches, `<5%` latency overhead).
2. **Novel Algorithm 2 — `Two-Level-Kulisch-Block-Accumulator` (`[PROMISING]`):** Combines fixed split-K scheduling with a row-independent power-of-2 scaled `int64` block superaccumulator (`0` ULP drift across runs/batches AND strictly lower FP64 rounding error under $\pm 12\sigma$ outlier cancellation, `<10%` overhead).
3. **Dead End D1 — `Dynamic-AtomicAdd-SplitK` (`[NOT PROMISING]`):** Nondeterministic SM arrival into FP32 `atomicAdd` causes nonzero ULP drift on `>10%` of outputs across runs.
4. **Dead End D2 — `Batch-Adaptive-Tile-Scheduler` (`[NOT PROMISING]`):** Changing `split_k` as a function of batch size `B` causes batch-dependent ULP drift and eval argmax flips.
5. **Dead End D3 — `Full-Software-FP128-Serial-Reduction` (`[NOT PROMISING]`):** Exact but serializes `K` and bypasses Tensor Cores (`>14x` latency overhead).

## Reproduction
```bash
/usr/bin/lean deterministic-floating-point-replay/proofs.lean
python3 deterministic-floating-point-replay/verify.py
pytest -q deterministic-floating-point-replay/
```
