# Ledger: Long-Horizon Agent Memory Garbage-Collection & Retrieval-Decay Bounds
- **Directory:** `long-horizon-agent-memory-gc/`
- **Audit Section(s):** `Section 4.13` (Long-Horizon 1,000-Turn Autonomous Agent Memory Extension)
- **Verification Contract:** `python3 long-horizon-agent-memory-gc/verify.py` (`PASS`) + `pytest -q long-horizon-agent-memory-gc/tests/` (`7/7 PASS`) + `/usr/bin/lean long-horizon-agent-memory-gc/proofs.lean` (`PASS`, 8 theorems, `0 sorry`)
- **Last Updated:** Wave 21 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`EpochGC-TriTierMem`** (Pinned Tier-0 + Append-Only Tier-1 + Tombstone Tier-2 Suffix, $E^*=16$) | `[PROMISING]` | W1 (1,000 turns): **`49.65×`** raw-token cut (`606.19M -> 12.21M`), **`15.82×`** cost cut vs Append-Only (`$185.12 -> $11.70`), **`4.90×`** vs FIFO (`$57.35`), **`84.08%`** KV hit rate, **`100.00%`** constraint recall, **`0.00%`** stale-fact rate, `0` OOMs | Exact invariant retention & exact zero-stale retrieval under canonical keys ($\eta=0$); Lean-checked | Suffers residual alias-induced stale errors (`6.42%–12.63%`) when key-aliasing noise $\eta > 0$ breaks exact tombstone matching, and higher peak ctx (`50.3K`) on heavy-tailed log bursts |
| **`Adaptive-Decay-HazardGC`** ($R^*$-Guarded Phase-Boundary GC + Token Cap + Similarity-Band-Gated Hazard Reranking) | `[PROMISING]` | W2 (8% aliasing): cuts stale rate **`4.80×`** vs static EpochGC (`12.63% -> 2.63%`, `97.37%` fact acc); W3 (bursty 4K–8K logs + 5% aliasing): cuts peak ctx **`-46.05%`** (`50,305 -> 27,138`), raw tokens **`-25.80%`**, **`0.00%`** stale rate, **`100.00%`** constraint recall, **`80.10%–83.55%`** KV hit rate | Exact Tier-0 retention; similarity-band-gated reranking eliminates global time-decay collapse | Requires calibrated similarity band $\Delta_{\text{band}} \approx 0.22$ and $R^* \ge 5.19$ guardrail; slightly higher cost on stationary clean W1 (`$11.95` vs `$11.70`) |
| **`PeriodicSummary+RecencyRAG` (Strong Baseline, $E=16$)** | `[MIXED]` | Low cost (`$10.83–$13.57`) and high KV hit rate (`84.34%–85.63%`), but iterative summary drift drops constraint recall to **`41.05%–44.21%`** and soft recency leaves **`33.16%–38.92%`** stale-fact errors | Lossy (unpinned summaries + soft recency) | Without immutable Tier-0 pinning and hard tombstones, 62 summary rewrites erode early invariants and high-cosine obsolete chunks outrank newer updates |
| **`Append-Only Raw` (Dead End 1)** | `[NOT PROMISING]` | Quadratic $O(T^2)$ explosion: **`557.07M–795.80M`** raw tokens (`49.65×` bloat on W1), **`$170.11–$243.11`** cost (`15.82×`), **OOMs 200K context window at Turn 121–179** (peak `1.11M–1.62M` tokens) | Exact transcript | Asymptotically unusable past $T \approx 150$ turns; quadratic cost & context-window OOM wall |
| **`Rolling FIFO W=16` (Dead End 2)** | `[NOT PROMISING]` | **`0.00%`** early-constraint recall across W1–W3; front-eviction shifts prefix offsets every turn, collapsing KV hit rate to **`2.78%–4.00%`**, inflating cost **`4.90×`** vs EpochGC (`$57.35` vs `$11.70`), **`82.11%–85.56%`** stale/missing facts | Lossy | Simultaneous catastrophic forgetting + total KV-prefix cache thrashing on every turn $t > W$ |
| **`Unversioned Vector RAG` (Dead End 3)** | `[NOT PROMISING]` | **`92.51%–95.14%`** stale-fact hallucination rate (`4.86%–7.49%` fact accuracy) and **`21.05%–35.79%`** early-constraint recall across W1–W3 | Lossy | Obsolete versions of mutated entities share high cosine similarity with queries and crowd out current state |
| **`Per-Turn Compaction E=1` (Dead End 4)** | `[NOT PROMISING]` | Violates $R^*=5.19$: KV hit rate collapses to **`17.55%–20.64%`**, cost inflates **`1.25×`** vs EpochGC (`$14.60` vs `$11.70`) despite 3.4K peak ctx, iterative drift drops constraint recall to **`1.05%–5.26%`** | Lossy | Rewriting the prefix every turn destroys KV caching AND causes exponential $(1-p)^T$ constraint decay |

## Reusable Verified Primitives (For Other Problems)
- **EOQ Square-Root Epoch Law (`long-horizon-agent-memory-gc/memory_models.py::compute_optimal_epoch`):** Closed-form optimal GC epoch $E^* = \max(\lceil R^* \rceil, \text{round}(\sqrt{2 C_{\text{gc}} / (\alpha w)}))$ balancing GC re-prefill overhead against intra-epoch cached-context growth while respecting hardware break-even $R^*$.
- **Prefix-Safe Three-Tier Prompt Layout (`EpochGCTriTierMem`):** Ordering `[System || Tier-0 Immutable Pinned] || [Tier-1 Append-Only Working] || [Tier-2 Dynamic Tombstone-Filtered Suffix]` guarantees `100%` invariant retention, `0%` stale retrieval under canonical keys, and `>84%` KV-prefix hit rate because dynamic retrievals sit strictly *after* working memory.
- **Similarity-Band-Gated Hazard Reranking (`AdaptiveDecayHazardGC._retrieve`):** Restricts exponential recency decay to candidates within $\Delta_{\text{band}}$ of $\max_j \cos(q, e_j)$, preventing unrelated recent chatter from drowning out valid older facts while resolving un-tombstoned key aliases (`4.80×` stale-rate reduction).
- **8 Machine-Checked Lean 4 Core Theorems (`long-horizon-agent-memory-gc/proofs.lean`):** Pure Lean 4.36.0 core (`Init` only, `0 sorry`, `0` custom axioms) proving quadratic-vs-linear separation, multi-epoch pinned invariance, FIFO eviction counterexample, tombstone stale-fact exclusion, prefix-cache amortization, AM-GM EOQ optimality, and $R^*$-guarded hazard amortization.

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `known_barrier` (Append-Only Raw Transcript Quadratic Explosion)
  - **`strategy`:** Retain full verbatim tool outputs across all 1,000 turns relying solely on KV-prefix caching ($\alpha=0.10$) to keep cost low.
  - **`breaks_at`:** Exceeds 200K context window at **Turn 121–179** (peak `1.11M–1.62M` tokens); even with infinite context, $O(T^2)$ raw tokens (`606.19M` on W1) push discounted cost to **`$185.12`** (`15.82×` above `EpochGC-TriTierMem`).
  - **`salvage`:** Append-only immutability *within* a bounded epoch of length $E^* = 16$ preserves `84.08%` KV hit rate at $O(T)$ linear cost.
  - **`closeness`:** Viable only for short trajectories ($T \le 30$ turns) where $T \cdot w \ll L_{\max}$.
- **`kind`:** `counterexample` (Rolling FIFO / Sliding Window Prefix Thrashing & Forgetting)
  - **`strategy`:** Bound context to a fixed rolling window of the last $W = 16$ turns by evicting the oldest turn from the front on each step.
  - **`breaks_at`:** At turn $t > W + t_{\text{pin}}$, early Turn-1 constraints drop to **`0.00%` recall** (Lean-proved in `fifo_eviction_drops_early_constraint`), AND front-eviction shifts every remaining token left, invalidating the KV cache every turn (**`2.78%–4.00%`** hit rate, **`4.90×`** cost blowup vs `EpochGC-TriTierMem`).
  - **`salvage`:** Bounded working memory works cleanly when cleared in **amortized epochs** ($E = E^*$) rather than per-turn front-pops, paired with a pinned Tier-0 head.
  - **`closeness`:** Only viable on stateless servers without KV-prefix caching and tasks with zero long-range constraints.
- **`kind`:** `counterexample` (Unversioned Vector-Only Episodic RAG Semantic Interference)
  - **`strategy`:** Index all past tool outputs and facts into a dense vector store and retrieve top-$k$ by cosine similarity without supersede tombstones.
  - **`breaks_at`:** Across 330–500 state mutations over 1,000 turns, obsolete versions retain high cosine similarity to entity queries, producing **`92.51%–95.14%` stale-fact errors** (`4.86%–7.49%` accuracy) and `21.05%–35.79%` constraint recall.
  - **`salvage`:** Dense vector indexing remains fast and accurate once augmented with atomic supersede tombstones (`0.00%` stale on W1) and similarity-band-gated hazard reranking (`0.00%–2.63%` stale under aliasing).
  - **`closeness`:** Only works for immutable append-only corpora (e.g., static Wikipedia/docs) with zero state mutations.
- **`kind`:** `regime_inversion` (Per-Turn Aggressive Compaction Below $R^*$)
  - **`strategy`:** Rewrite/compact the running summary prefix on every turn ($E = 1 < R^* = 5.19$) to minimize peak context length.
  - **`breaks_at`:** Prefix mutation every turn destroys KV caching (**`17.55%–20.64%`** hit rate), inflating total cost **`1.25×`** above `EpochGC-TriTierMem` (`$14.60` vs `$11.70`) despite `7×` smaller peak context (`3.4K` vs `23.8K`), while 1,000 sequential rewrites erode early-constraint recall to **`1.05%–5.26%`**.
  - **`salvage`:** Distillation/compaction succeeds once amortized at epoch boundaries $E \ge \max(\lceil R^* \rceil, E^*)$ with Tier-0 invariants excluded from rewriting.
  - **`closeness`:** Only viable if prefix KV-cache discount $\alpha = 1.0$ (no caching) AND exact lossless state extraction replaces lossy prose summarization.
- **`kind`:** `false_step` (Global Multiplicative Exponential Time-Decay in Long-Horizon RAG)
  - **`strategy`:** Apply global multiplicative decay $\text{sim}(q, e) \cdot e^{-\lambda (t - t_e)}$ across all episodic entries to suppress stale aliases.
  - **`breaks_at`:** On W1 (`lambda=0.008`), valid unmutated facts aged 500+ turns lose $98\%$ of their score ($e^{-4} \approx 0.018$), allowing unrelated recent chatter to outrank true facts and causing **`23.78%` false misses**.
  - **`salvage`:** Restricting hazard decay strictly to the **similarity-equivalence band** ($\text{sim} \ge \max \text{sim} - \Delta_{\text{band}}$) recovers **`98.92%–100.00%`** accuracy while retaining `4.80×` alias stale-rate reduction.
  - **`closeness`:** Global decay only works when every entity mutates at a uniform fast rate with no long-lived static facts.

## Open Frontier (Reductions & Next Subgoals)
- [ ] Integrate learned online entity-resolution (canonical key merging) with `Adaptive-Decay-HazardGC` to push W2 alias-induced stale rate from `2.63%` down to `<0.5%`.
- [ ] Couple `EpochGC-TriTierMem` with `kv-tiering-cxl-nvme` so evicted Tier-1 epoch KV blocks can be cheaply offloaded to CXL/NVMe for zero-prefill episodic backtracking.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.13 (Long-Horizon Agent Memory GC & Retrieval-Decay Bounds):** `[Empirical Note — Promising / 4 Dead Ends Falsified]` Extending agentic serving to 1,000-turn autonomous trajectories (`long-horizon-agent-memory-gc/`, 8 pure Lean 4.36.0 core theorems) proves an EOQ square-root optimal GC epoch law $E^* = \sqrt{2 C_{\text{gc}} / (\alpha w)}$: `EpochGC-TriTierMem` delivers **`49.65×`** raw-token reduction, **`15.82×`** cost cut vs Append-Only (`4.90×` vs Rolling FIFO), **`84.08%`** KV-prefix hit rate, **`100.00%`** early-constraint recall, and **`0.00%`** stale-fact rate, while `Adaptive-Decay-HazardGC` adds `4.80×` alias stale-rate reduction and `-46.05%` peak-context reduction on bursty noisy trajectories; Append-Only OOMs by Turn 121–179, Rolling FIFO drops constraint recall to `0%` and KV hit rate to `3.7%`, Unversioned Vector RAG suffers `92.5%–95.1%` stale-fact errors, and Per-Turn Compaction ($E=1 < R^*$) collapses KV hit rate to `17.6%–20.6%` and constraint recall to `1.1%–5.3%`.
