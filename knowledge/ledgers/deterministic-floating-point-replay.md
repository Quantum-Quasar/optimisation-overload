# Ledger: Deterministic Floating-Point Replay & Batch-Invariant GEMM
- **Directory:** `deterministic-floating-point-replay/`
- **Audit Section(s):** `Wave 60 — Bitwise-Reproducible GPU Reduction & Batch-Invariant GEMM`
- **Verification Contract:** `python3 deterministic-floating-point-replay/verify.py` (`PASS`)
- **Last Updated:** Wave 60 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `Fixed-SplitK-Binary-Tree-GEMM` | `[PROMISING]` | `0` ULP run & batch drift, `0` eval flips, `<=1.05x` latency overhead | Bitwise-exact invariance (`0` ULP) | Canonical `k_tile` + fixed binary tree eliminates SM race & batch-size dependence |
| `Two-Level-Kulisch-Block-Accumulator` | `[PROMISING]` | `0` ULP run & batch drift, strictly lower FP64 error under $\pm 12\sigma$ outliers, `<=1.10x` latency | Bitwise-exact invariance + near-FP64 accuracy | Power-of-2 block-scaled `int64` superaccumulator restores associativity |
| `Dynamic-AtomicAdd-SplitK` | `[NOT PROMISING]` | `>10%` bit-mismatch rate across runs, nonzero ULP drift | No | Unordered SM arrival into FP32 `atomicAdd` breaks associativity |
| `Batch-Adaptive-Tile-Scheduler` | `[NOT PROMISING]` | Nonzero ULP drift between `B=1` and `B=32`, triggers eval flips | No | `split_k(B)` alters summation tree topology across batch sizes |
| `Full-Software-FP128-Serial-Reduction` | `[NOT PROMISING]` | `14.5x` latency overhead vs baseline | Bitwise-exact | Bypasses Tensor Cores and serializes `K`-dimension |

## Reusable Verified Primitives (For Other Problems)
- **`Fixed-SplitK-Canonical-Tree`**: Decoupling `k_tile` from batch size `B` and reducing chunks via a fixed binary tree guarantees 0-ULP batch- and run-invariance at `O(log2 S)` barrier cost (`simulator.py`, `proofs.lean` Theorems 1–5, 9).
- **`Row-Independent-Int64-Superaccumulator`**: Scaling partial products by `2^(p - ceil(log2(max|A_i| * max|B_j|)))` makes reduction strictly associative and permutation-invariant (`simulator.py`, `proofs.lean` Theorems 6–8).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** `Dynamic-AtomicAdd-SplitK` — accumulate partial K-tiles directly into global memory via unordered FP32 `atomicAdd`.
  - **`breaks_at`:** Any `split_k >= 2` with `>= 2` concurrent SMs; produces `>10%` bit-mismatch rate across identical runs on adversarial $\pm 12\sigma$ inputs.
  - **`salvage`:** Per-tile MMA inner-loop schedule remains valid once global `atomicAdd` is replaced by a workspace buffer + deterministic binary tree merge.
  - **`closeness`:** Only deterministic when `split_k = 1` (single CTA per output tile), which under-utilizes SMs on small-batch GEMMs.
- **`kind`:** `regime_inversion`
  - **`strategy`:** `Batch-Adaptive-Tile-Scheduler` — dynamically pick `split_k(B)` (`8` for `B<=4`, `4` for `B<=16`, `1` for `B>16`) to maximize occupancy.
  - **`breaks_at`:** Any evaluation or RLHF rollout pipeline comparing single-request (`B=1`) against batched (`B=32`) inference; produces nonzero ULP drift and argmax flips on near-tie logits.
  - **`salvage`:** Occupancy heuristic still works if `split_k` is fixed globally per model layer shape `(K, N)` rather than per batch `B`.
  - **`closeness`:** Holds only when batch size `B` is strictly constant across training, eval, and serving.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** `Full-Software-FP128-Serial-Reduction` — emulate IEEE-754 quad precision serially along `K`.
  - **`breaks_at`:** Incurs `14.5x` latency overhead (`>10x` budget) by bypassing GPU Tensor Cores and serializing `K`.
  - **`salvage`:** Exact ground-truth oracle for unit testing low-precision accumulators.
  - **`closeness`:** Only viable offline for small golden-reference verification tests, never in production kernels.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `Two-Level-Kulisch-Block-Accumulator` to FP8 E4M3/E5M2 Tensor Core MMA tiles with Ozaki-II multi-slice splitting.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 60:** `[Empirical Note — Promising]` Fixing `k_tile` independently of batch size `B` with a canonical binary reduction tree (and optionally a block-scaled `int64` superaccumulator) achieves `0`-ULP run and batch invariance at `<5%–10%` overhead, whereas dynamic `atomicAdd` split-K and batch-adaptive schedulers both cause reproducible ULP/eval drift.
