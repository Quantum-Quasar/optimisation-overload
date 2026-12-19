# Ledger: High-Throughput MicroVM / Firecracker Sandbox Pooling & Dep-Cached Code-RLVR
- **Directory:** `verifiable-code-sandbox-pool-opt/`
- **Audit Section(s):** Wave 47 — Code-RLVR Verification Systems & Sandbox Pooling
- **Verification Contract:** `python3 verifiable-code-sandbox-pool-opt/verify.py` (`PASS`)
- **Last Updated:** Wave 47 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `Prewarmed-Snapshot-MicroVM-Pool`** | `[PROMISING]` | Sustains **192,000 rpm** on 128 vCPUs (**21.55x** vs F1); **13.7x** RAM savings via CoW (`2,560 MB` vs `35,072 MB`); **0.0%** contamination vs `19.05%` in F2 | Exact isolation + 9 Lean 4 theorems | CoW Firecracker snapshot restore (`8 ms`) + watermark pooling eliminates cold boot & venv setup while preserving full VM isolation |
| **Algo 2: `ContentAddressed-DepCache-SmithsOrder`** | `[PROMISING]` | **5.97x** mean latency speedup vs F3 (`41.38 ms` vs `247.0 ms`), `99.6%` dep-cache hit rate, **0** verdict mismatches | Exact boolean verdict parity | SHA-256 overlayfs layer cache avoids repeated `140 ms` imports; Smith's rule ($\min c_i/q_i$) minimizes expected failing-rollout cost |
| **F1: Cold-Start Container-Per-Rollout** | `[NOT PROMISING]` | Caps 128-vCPU throughput at `8,909.5 rpm` (**11.2x** below 100K/min target; requires `1,436.7` vCPUs) | Exact Little's Law | `180 ms` container boot + `600 ms` venv setup dominates `862 ms` total service time |
| **F2: Unisolated Shared-Process `exec()` Pool** | `[NOT PROMISING]` | `19.05%` cross-rollout contamination (`381/2,000` poisoned rollouts) at `1.5%` buggy-code rate | Empirical simulation | Untrusted RLVR code mutating globals/`os.environ`/modules silently corrupts subsequent rollouts on the same worker |
| **F3: Static Full-Suite Sequential (No Cache)** | `[NOT PROMISING]` | `247.0 ms` mean latency (**5.97x** slower than Algo 2) | Exact + simulation | Re-imports packages every rollout and executes heavy integration tests even after smoke tests already failed |

## Reusable Verified Primitives (For Other Problems)
- **`CoWSnapshotMicroVMPool`**: Little's-Law capacity & CoW memory model (`verifiable-code-sandbox-pool-opt/simulator.py`: `evaluate_microvm_pool_throughput`; `proofs.lean`: `littles_law_concurrency_bound`, `warm_pool_meets_100k_rpm_target`, `cow_snapshot_memory_strict_savings`).
- **`SmithsRuleFailFastScheduler`**: Optimal $\min(c_i / q_i)$ test ordering with proved exact boolean verdict equivalence (`simulator.py`: `order_tests_smiths_rule`, `execute_test_suite_exact`; `proofs.lean`: `fail_fast_exact_verdict_equivalence`, `smiths_rule_exchange_optimal`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `hardware_wall`
  - **`strategy`:** F1 — Cold-starting a fresh container + Python `venv` per RLVR code rollout.
  - **`breaks_at`:** Target throughput $\ge 100{,}000$ rollouts/min ($1{,}666.7$ rps) on a 128-vCPU node: `862 ms` service time yields only `8,909.5 rpm` (`11.2x` short) and would require `1,436.7` vCPUs.
  - **`salvage`:** Cold container build remains useful offline once per unique SHA-256 dependency manifest to materialize the immutable CoW snapshot image.
  - **`closeness`:** Viable only for low-throughput evaluation ($<5{,}000$ rollouts/min) or multi-thousand-vCPU elastic verification clusters.
- **`kind`:** `counterexample`
  - **`strategy`:** F2 — Running untrusted LLM rollouts inside a shared-process Python `exec()` worker pool to avoid VM overhead.
  - **`breaks_at`:** Untrusted RLVR rollouts with even `1.5%` state-mutating/buggy generations across 32 workers: causes `19.05%` cross-rollout reward contamination (`381/2,000` rollouts), poisoning RLVR policy gradients.
  - **`salvage`:** Pre-imported forked worker pools remain safe ONLY when nested inside an ephemeral CoW microVM that is discarded after each rollout.
  - **`closeness`:** Acceptable only for pure side-effect-free DSLs with verified sandboxed interpreters (e.g., restricted AST evaluators without `sys`/FFI).
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** F3 — Running all unit tests sequentially without dependency caching or Smith's-rule fail-fast ordering.
  - **`breaks_at`:** Typical RLVR pass rates $p \in [0.15, 0.45]$ with heterogeneous test costs (`2 ms`–`35 ms`): wastes `205.6 ms` per rollout (`5.97x` slower than Algo 2).
  - **`salvage`:** Full-suite execution is only needed when computing partial-credit shaped rewards (fraction of tests passed) rather than binary RLVR pass/fail rewards.
  - **`closeness`:** Overhead shrinks only when policy pass rate approaches $p \ge 0.95$ and dependency environments are pre-cached.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Prewarmed-Snapshot-MicroVM-Pool` with `dapo-clip-higher-dynamic-sample/` to allocate higher verification priority to non-degenerate active prompt groups.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 47 (Verifiable Code Sandbox Pool Optimization):** `[Empirical Note — Promising]` CoW Firecracker snapshot pooling (`Prewarmed-Snapshot-MicroVM-Pool`) sustains `192,000` rollouts/min on 128 vCPUs (`21.55x` vs cold-start containers, `13.7x` CoW RAM savings, `0.0%` contamination vs `19.05%` in shared `exec()`), while SHA-256 dependency caching + Smith's-rule fail-fast testing speeds up verification `5.97x` with `0` verdict mismatches (9 Lean 4.36.0 theorems, `verifiable-code-sandbox-pool-opt/`).
