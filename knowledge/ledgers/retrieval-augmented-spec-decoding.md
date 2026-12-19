# Ledger: Non-Parametric Suffix-Automaton & Corpus-Retrieval Speculative Decoding (REST/PLD++)
- **Directory:** `retrieval-augmented-spec-decoding/`
- **Audit Section(s):** Wave 38 — Retrieval-Augmented Speculative Decoding (REST/PLD++)
- **Verification Contract:** `python3 retrieval-augmented-spec-decoding/verify.py` (`PASS`)
- **Last Updated:** Wave 38 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Algo 1: `SuffixAutomatonPLDPlus`** | `[PROMISING]` | **510.4x** fewer lookup ops vs F1 (`160` vs `81,660` at $T=4096$), `20/20` hits, `4,579 <= 8,191` states, `0 B` draft VRAM | Exact lossless (`TVD = 6.94e-18`) | Online Suffix Automaton gives $O(1)$ amortized transitions + exact rejection sampling |
| **Algo 2: `CorpusTrieRESTSpecDecoder`** | `[PROMISING]` | Top-2 ranked tree branches in **13** trie ops; **3.074x** expected speedup ($\alpha=0.80, \gamma=5$), `0 B` draft VRAM | Exact lossless (`TVD = 6.94e-18`) | Hash-indexed corpus trie delivers $O(1)$ edge lookup and exact tree verification |
| **F1: `LinearScanPromptLookup`** | `[NOT PROMISING]` | **81,660** token comparisons over 20 queries at $T=4096$ (**510.4x** slower lookup than SAM) | Exact match, slow | $O(T \cdot |q|)$ backward scan scales linearly with context length |
| **F2: `LossyGreedySuffixAccept`** | `[NOT PROMISING]` | **TVD = 0.6200** distribution drift vs target model | **Lossy / broken** | Accepting whenever $p(x) \ge \tau$ biases sampling toward draft distribution |
| **F3: `UnboundedDraftLengthGamma`** | `[NOT PROMISING]` | **0.457x** net slowdown at $\gamma=32, \alpha=0.25$ | Exact, net slower | Expected accepted tokens saturate at $1.33$ while verification cost grows linearly with $\gamma$ |

## Reusable Verified Primitives (For Other Problems)
- **`OnlineLinearSuffixAutomatonDrafter`**: Online $O(N)$ Suffix Automaton ($\le 2n - 1$ states) with $O(1)$ amortized transition for zero-VRAM prompt-lookup speculative drafting. Lives in `retrieval-augmented-spec-decoding/simulator.py` (`OnlineSuffixAutomaton`) and `proofs.lean` (`sam_state_count_linear_space`, `o1_trie_vs_linear_scan_crossover`).
- **`HashIndexedRESTCorpusTrie` + `ExactLosslessRejectionKernel`**: $O(1)$-edge corpus suffix trie paired with exact Leviathan/Chen rejection sampling (`TVD = 0`). Lives in `simulator.py` (`CorpusSuffixTrieREST`, `exact_lossless_rejection_marginal`) and `proofs.lean` (`exact_lossless_acceptance_case_le`, `exact_lossless_acceptance_case_gt`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** F1 — Brute-force backward substring scan over prompt history at every decode step.
  - **`breaks_at`:** Context length $T \ge 2048$ (`81,660` ops vs `160` for SAM at $T=4096$, `510.4x` overhead).
  - **`salvage`:** Serves as an exact correctness oracle for testing Suffix Automaton continuations on short contexts.
  - **`closeness`:** Acceptable only for tiny prompts ($T \le 256$).
- **`kind`:** `false_step`
  - **`strategy`:** F2 — Accepting retrieved corpus/prompt suffix tokens whenever $p_{\text{target}}(x) \ge \tau$ without exact rejection sampling.
  - **`breaks_at`:** Any stochastic sampling ($T > 0$) where $q_{\text{draft}} \ne p_{\text{target}}$ (`TVD = 0.6200`).
  - **`salvage`:** Retrieved draft spans are lossless once verified through exact rejection sampling (Algo 1 / Algo 2).
  - **`closeness`:** Exact only under greedy argmax decoding ($T = 0$) with strict argmax equality check.
- **`kind`:** `regime_inversion`
  - **`strategy`:** F3 — Speculating unbounded draft lengths ($\gamma = 32$) regardless of empirical acceptance rate $\alpha$.
  - **`breaks_at`:** $\gamma \ge 16$ when $\alpha \le 0.30$ (`0.457x` net throughput slowdown at $\gamma=32, \alpha=0.25$).
  - **`salvage`:** Adapting $\gamma$ online using an EMA of observed acceptance rate $\hat{\alpha}$ keeps speedup strictly $> 1.0\times$.
  - **`closeness`:** Only beneficial when $\alpha \ge 0.90$ (e.g., verbatim code copy-paste).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Fuse `OnlineSuffixAutomaton` (in-context PLD++) with `CorpusSuffixTrieREST` (external repo corpus) into a hybrid fallback tree drafter with adaptive $\gamma(\hat{\alpha})$.
- [ ] Compose with `speculative-kv-compress-coopt/` to verify multi-branch REST trees under quantized KV caches.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 38 (Retrieval-Augmented Speculative Decoding):** `[Empirical Note — Promising]` `SuffixAutomatonPLDPlus` and `CorpusTrieRESTSpecDecoder` cut prompt-lookup operations by `510.4x` vs linear scan (`F1`, `160` vs `81,660` ops at $T=4096$), deliver `3.074x` expected speedup with `0 B` draft VRAM and exact lossless `TVD = 6.94e-18` (eliminating `F2`'s `0.6200` TVD drift and `F3`'s `0.457x` unbounded-$\gamma$ slowdown) (`retrieval-augmented-spec-decoding/`, 10 Lean 4.36.0 theorems).
