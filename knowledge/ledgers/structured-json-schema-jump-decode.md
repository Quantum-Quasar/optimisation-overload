# Ledger: Deterministic Schema-Forced Multi-Token Jump-Forward Decoding
- **Directory:** `structured-json-schema-jump-decode/`
- **Audit Section(s):** `Sec 6.4`
- **Verification Contract:** `python3 structured-json-schema-jump-decode/verify.py` (`PASS`)
- **Last Updated:** Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `Lookahead-PrefixTrie-JumpSpec` | `[PROMISING]` | `5.13x` speedup vs TBT, `360` vs `1,881` forward passes (`80.9%` jumped), `0` KV corruptions, `0` BPE mismatches | Yes (exact token & KV parity) | Coalesces both singular DFA structural spans and post-disambiguation enum suffixes with piggybacked 1-pass KV sync |
| `Coalesced-DFA-JumpForward-BatchedKV` | `[PROMISING]` | `3.21x` speedup vs TBT, `581` vs `1,881` forward passes (`69.1%` jumped), `0` KV corruptions, `0` BPE mismatches | Yes (exact token & KV parity) | Coalesces constant JSON/XML/SQL structural spans into BPE-aligned jump tables + batched KV update |
| `TokenByToken-LogitMask-Only` | `[NOT PROMISING]` | `1.00x` baseline (`1,881` serial GPU forward passes) | Yes | Wastes `69%–81%` of HBM-bound decode passes on zero-entropy forced schema tokens |
| `Naive-SkipKV-JumpForward` | `[NOT PROMISING]` | `60/60` (`100%`) KV-corrupted outputs for negligible `1%` speed delta (`3.24x` vs `3.21x`) | No (`100%` KV corrupt) | Omitting jumped tokens from KV cache breaks attention conditioning on all subsequent fields |
| `CharNaive-Unaligned-Jump` | `[NOT PROMISING]` | `280` BPE boundary mismatches across 60 documents | No (`280` BPE splits) | Raw string concatenation splits canonical BPE merges (`": "`, `","`), causing retokenization drift |

## Reusable Verified Primitives (For Other Problems)
- **Piggybacked Batched-KV Jump Synchronization (`piggyback_kv_beats_serial`)**: Feeds $m$ jumped tokens alongside the next free token in 1 forward pass (`t_step + m * t_kv` vs `(m+1) * t_step`), preserving exact KV state at `<1%` overhead vs skipping KV.
- **Prefix-Trie Enum Suffix Coalescing (`enum_suffix_jump_positive`, `prefix_trie_dominates_dfa_only`)**: Converts any multi-token enum into a 1-token branch + deterministic suffix jump.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier`
  - **`strategy`:** `TokenByToken-LogitMask-Only` — Running 1 GPU decode pass per token even when the DFA allows only 1 legal token.
  - **`breaks_at`:** Any structured schema where forced structural + enum tokens exceed 30% of output (`69.1%–80.9%` wasted forward passes here).
  - **`salvage`:** Logit mask infrastructure is still required at non-singular (branching/free) states.
  - **`closeness`:** Competitive only on unconstrained prose where forced spans are `<5%`.
- **`kind`:** `false_step`
  - **`strategy`:** `Naive-SkipKV-JumpForward` — Emitting forced schema tokens directly to output without feeding them through the model's KV cache.
  - **`breaks_at`:** Every multi-field structured document (`60/60` corrupted outputs) because downstream value generation loses attention over preceding keys/tags.
  - **`salvage`:** Jump-table emission itself is sound once paired with piggybacked 1-pass KV sync (costing only `0.08 ms/tok`).
  - **`closeness`:** Safe ONLY for trailing closing delimiters emitted immediately before `<EOS>` (where no future tokens attend to them).
- **`kind`:** `counterexample`
  - **`strategy`:** `CharNaive-Unaligned-Jump` — Concatenating raw forced strings without BPE boundary alignment.
  - **`breaks_at`:** Punctuation-adjacent tokens (`","`, `":"`, `></`) where BPE merges span across forced/free boundaries (`280` mismatches across 60 docs).
  - **`salvage`:** Pre-compiling jump spans directly in canonical BPE token-ID space eliminates 100% of mismatches.
  - **`closeness`:** Safe only for character-level or byte-level models with no multi-character BPE merges.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `Lookahead-PrefixTrie-JumpSpec` with batched heterogeneous speculative decoding (`multi-draft-parallel-verify-batch/`) so free-text fields inside JSON are speculatively drafted while structural spans jump at 0 FLOPs.
- [ ] Extend prefix-trie coalescing to regex-constrained numeric formats (ISO-8601 timestamps, UUID hyphens).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 6.4:** `[Empirical Note — Promising]` BPE-aligned DFA + prefix-trie jump-forward decoding with piggybacked KV sync (`structured-json-schema-jump-decode/`) achieves `5.13x` speedup (`360` vs `1,881` forward passes, `80.9%` jumped) with `0` KV corruptions and `0` BPE mismatches across JSON/XML/SQL workloads.
- **Section 6.4:** `[Empirical Note — Not Promising / Falsified]` Token-by-token logit masking (`1.00x`), KV-skipping jump-forward (`60/60` corrupted KV states), and character-naive unaligned jumping (`280` BPE mismatches) are falsified.
