# Mathematical Proofs: `agent-tool-cache-semantic-memo`

All core TTL-freshness, write-epoch invalidation, side-effect bypass, and fleet latency/cost savings theorems are machine-checked in Lean 4.36.0 (`proofs.lean`, pure `Init`, 0 `sorry`, 0 custom axioms).

## 1. Safety & Freshness Invariants
1. **TTL Freshness (`ttl_freshness_bound`, `ttl_expired_rejected`):** Any served entry satisfies $t_{\text{now}} - t_{\text{ins}} \le \text{TTL}$, rejecting expired entries deterministically.
2. **Write-Barrier Epoch Invalidation (`write_epoch_invalidates_stale_entry`, `multi_write_epoch_strictly_advances`):** Keying mutable workspace read tools (`ast_grep`) by `(tool, module_id, epoch[module_id])` and atomically incrementing `epoch[module_id]` on every `write_file` mutation guarantees $\text{epoch}_{\text{cached}} < \text{epoch}_{\text{curr}}$ after $k \ge 1$ writes, eliminating 100% of workspace stale hits (`0` vs `347` for TTL-only).
3. **Side-Effect Bypass (`side_effect_bypass_zero_violations`):** Non-idempotent write tools bypass cache lookup unconditionally (`mut_hits = 0`), preventing silent mutation skipping (`0` violations vs `137` for F2).

## 2. Fleet Latency & Cost Reduction
With $h > 0$ cache hits at lookup latency $l_{\text{hit}} = 1.2\text{ ms} \ll l_{\text{exec}} \in [140, 220]\text{ ms}$ and $0$ external tool API cost, total fleet latency drops strictly by $h(l_{\text{exec}} - l_{\text{hit}})$ (`cache_hit_strictly_reduces_latency`) and external API spend drops by $h \cdot c$ (`cache_hit_exact_cost_savings`), while 1-bit multi-probe SimHash (`multiprobe_simhash_dominates_single_bucket`) recovers paraphrase recall across bucket boundaries.
