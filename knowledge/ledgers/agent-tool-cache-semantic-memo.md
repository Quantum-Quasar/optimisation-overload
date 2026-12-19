# Ledger: Semantic-Hash Memoization & TTL-Bounded Deterministic Tool Caching
- **Directory:** `agent-tool-cache-semantic-memo/`
- **Audit Section(s):** Wave 55 — Semantic-Hash Memoization & TTL-Bounded Deterministic Tool-Result Caching for Agent Fleets
- **Verification Contract:** `python3 agent-tool-cache-semantic-memo/verify.py` (`PASS`)
- **Last Updated:** Wave 55 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `Canonical-SemHash-TTL-Cache`** | `[PROMISING]` | **`45.2%`** exact hit rate (`2.11x` F1), **`-65.1%`** latency, **`-71.1%`** cost, **`0`** sem FP, **`0`** mut viol | Exact trace + Lean 4 (`ttl_freshness_bound`) | Strong for pure read-only tools, but leaks `347` workspace stale hits without write epochs |
| **Algo 2: `Epoch-Versioned-SemMemo`** | `[PROMISING]` | **`53.2%`** exact hit rate (`2.49x` F1), **`-57.8%`** latency, **`-64.8%`** cost, **`0`** workspace stale, **`0`** FP, **`0`** mut viol | Exact trace + Lean 4 (`write_epoch_invalidates_stale_entry`) | Atomic per-module write-barrier epoch invalidation + 1-bit multi-probe SimHash |
| **F1: `Exact-String-NoTTL-Cache`** | `[NOT PROMISING]` | Only **`21.4%`** exact hit rate; serves **`427`** stale hits (`361` workspace stale) | Exact trace | Raw unnormalized string keys miss formatting/paraphrase variants and ignore writes/TTL |
| **F2: `Aggressive-Unbounded-SemCache`** | `[NOT PROMISING]` | **`1,235`** corrupted responses: **`863`** stale, **`235`** semantic FP, **`137`** skipped write mutations | Exact trace | Low cosine threshold (`0.38`) + missing mutation bypass breaks agent correctness |
| **F3: `No-Cache-Direct-Fleet`** | `[NOT PROMISING]` | **`0.0%`** hit rate, **`0.0%`** latency/cost savings across 2,400 calls | Exact trace | Redundantly re-executes identical research and code-search tool calls |

## Reusable Verified Primitives (For Other Problems)
- **`WriteBarrierEpochKeyer`**: Keys workspace-dependent read caches by `(tool, module_id, epoch[module_id])` and bumps `epoch` atomically on every write (`agent-tool-cache-semantic-memo/simulator.py:run_cache_policy`, proved in `proofs.lean:write_epoch_invalidates_stale_entry`).
- **`MultiProbeSimHashVerifier`**: 5-bit LSH SimHash with 1-bit Hamming neighbor probing + exact cosine verification ($\tau \ge 0.91$) (`simulator.py:run_cache_policy`, `proofs.lean:multiprobe_simhash_dominates_single_bucket`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `gap`
  - **`strategy`:** F1 — Raw unnormalized string-key caching without TTL or write invalidation.
  - **`breaks_at`:** Agent fleets with $\ge 50\%$ syntactic arg-order/whitespace variance or semantic paraphrases: exact hit rate collapses to `21.4%` while serving `427` stale hits (`361` workspace stale).
  - **`salvage`:** Exact canonical key lookup remains the fast-path tier before semantic SimHash lookup in Algo 2.
  - **`closeness`:** Only viable for strictly canonicalized, immutable, non-paraphrased RPCs.
- **`kind`:** `counterexample`
  - **`strategy`:** F2 — Aggressive low-threshold ($\tau = 0.38$) semantic cache without TTL or side-effect guard.
  - **`breaks_at`:** Multi-turn coding fleets with mutations and distinct intents: triggers `235` semantic false positives, `863` stale hits, and `137` skipped `write_file` side-effect violations.
  - **`salvage`:** Cosine similarity verification is safe once gated by $\tau \ge 0.90$, strict mutation bypass, and write-barrier epochs.
  - **`closeness`:** Never safe for side-effecting tools; requires $\tau \ge 0.90$ even for pure read-only retrieval.
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** F3 — Direct uncached execution for all multi-turn agent tool calls.
  - **`breaks_at`:** Zipfian multi-turn agent fleets (`2,400` calls): incurs `100%` tool latency and API cost despite `>53%` safely memoizable exact repeats/paraphrases.
  - **`salvage`:** Direct execution remains mandatory for non-idempotent mutation tools (`write_file`).
  - **`closeness`:** Only justified when every tool call is unique or mutates global state.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `Epoch-Versioned-SemMemo` to cross-agent distributed Redis/Valkey L2 caches with sub-millisecond pub/sub epoch invalidation.
- [ ] Compose with speculative tool-DAG prefetching (`agentic-tool-spec-prefetch-dag/`) to memoize speculative prefetches safely.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 55 (Agent Tool Semantic-Hash Memoization):** `[Empirical Note — Promising]` `Epoch-Versioned-SemMemo` delivers `53.2%` exact hit rate (`2.49x` exact-string cache), `-57.8%` fleet tool latency, and `-64.8%` API cost with `0` workspace stale hits, `0` semantic false positives, and `0` side-effect violations, falsifying unnormalized string caches (`427` stale hits) and unguarded low-threshold semantic caches (`137` skipped mutations, `235` FP) (`agent-tool-cache-semantic-memo/`, 9 Lean 4.36.0 theorems).
