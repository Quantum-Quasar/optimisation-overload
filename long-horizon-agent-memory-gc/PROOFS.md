# Mathematical Proofs & Complexity Bounds: `long-horizon-agent-memory-gc`

All 8 core theorems below are **machine-checked in pure Lean 4.36.0 core (`Init` only, 0 `Mathlib`, 0 `sorry`, 0 custom axioms)** in `long-horizon-agent-memory-gc/proofs.lean` (`lean long-horizon-agent-memory-gc/proofs.lean`).

---

## 1. Quadratic Append-Only Token Explosion vs. Linear Epoch-GC Separation

### Theorem 1 (`append_only_quadratic_tokens`)
Let an autonomous agent append $w$ tokens per turn over a horizon of $T$ turns without garbage collection. The cumulative raw attention/context tokens processed over turns $t = 1, \dots, T$ satisfy:
$$2 \sum_{t=1}^{T} (t \cdot w) = w \cdot T (T + 1) \implies W_{\text{append}}(T) = \Theta(w T^2).$$

**Proof Sketch:** By induction on $T$. Base case $T = 0$ is $0 = 0$. Inductive step:
$$2 \left(\sum_{t=1}^{n} t w + (n+1) w\right) = w n (n+1) + 2 w (n+1) = w (n+1)(n+2). \quad \square$$

### Theorem 2 (`epoch_gc_linear_tokens` & `quadratic_vs_linear_separation_1000t`)
Under `EpochGC-TriTierMem` with fixed epoch length $E \ge 1$, base fixed context $L_{\text{base}} = L_{\text{pin}} + L_{\text{ret}}$, and $K$ epochs covering horizon $T = K \cdot E$, total raw tokens satisfy:
$$2 W_{\text{epoch}}(K, E) = K \left(2 E L_{\text{base}} + w E (E + 1)\right) = \Theta(T \cdot (L_{\text{base}} + w E)).$$
Since $E$ is a constant independent of $T$, $W_{\text{epoch}} = O(T)$ is strictly **linear** in horizon $T$, giving an asymptotic separation factor $\frac{W_{\text{append}}}{W_{\text{epoch}}} = \Theta(T / E)$.

**Concrete 1,000-Turn Bound (Lean-verified via `decide`):** At $T = 1{,}000$, $w = 1{,}200$, $L_{\text{base}} = 2{,}000$, $E = 16$, $K = 63$:
$$40 \cdot \left(63 \cdot (2 \cdot 16 \cdot 2000 + 1200 \cdot 16 \cdot 17)\right) < 1200 \cdot 1000 \cdot 1001,$$
proving strictly greater than **$40\times$** raw-token reduction (empirically **$49.65\times$** on `W1_Coding_1000T_Clean`: `606.19M -> 12.21M` tokens).

---

## 2. Pinned-Invariant 100% Retention Invariance & Rolling FIFO Counterexample

### Theorem 3 (`pinned_invariant_retention_after_gc` & `pinned_invariant_100pct_multi_epoch`)
Let the Tri-Tier memory state be $s = (\mathcal{S}_{\text{pin}}, \mathcal{W})$ where Tier-0 $\mathcal{S}_{\text{pin}}$ is placed at prefix indices $[0, L_{\text{pin}})$ and `epochGCStep(s, newW) = (s.pinned, newW)` clears only Tier-1 working memory $\mathcal{W}$. By structural induction over any finite sequence of $n \in \mathbb{N}$ GC epochs:
$$\forall c \in s.\text{pinned}, \quad c \in (\text{runEpochs } s \text{ payloads}).\text{pinned}.$$
Thus early hard invariants enjoy **exact 100.0% retention** across arbitrary horizons $T \to \infty$ with zero summarization drift.

### Theorem 4 (`fifo_eviction_drops_early_constraint`)
Conversely, let `fifoWindow W history = history.drop (history.length - W)` be a rolling sliding window of capacity $W$ turns. If constraint $c$ is introduced at Turn 0 and $W$ subsequent turns `tail` (with `tail.length = W` and $c \notin \text{tail}$) arrive, then:
$$c \notin \text{fifoWindow } W (c :: \text{tail}).$$
Consequently, rolling FIFO suffers **0.0% early-constraint recall** for all turns $t > W + t_{\text{pin}}$ (empirically verified: `0.00%` across all 3 workloads at $W = 16$).

---

## 3. Tombstone-Versioned Episodic Store: Zero Stale-Fact Retrieval

### Theorem 5 (`tombstone_excludes_superseded_facts`)
Let each Tier-2 episodic record be $r = (\text{key}, \text{version}, \text{tombstoned} \in \{\text{false}, \text{true}\})$. Define:
- `upsertFact(k, v_new, db)`: atomically sets `tombstoned := true` on every existing record in `db` with `r.key = k`, then inserts `(k, v_new, false)`.
- `liveRetrieve(db)`: filters strictly on `!r.tombstoned`.

Then for any record $r \in \text{liveRetrieve}(\text{upsertFact}(k, v_{\text{new}}, \text{db}))$ with $r.\text{key} = k$, we have $r.\text{version} = v_{\text{new}}$.

**Consequence:** Under canonical key lineage ($\eta = 0$), **0.00%** superseded/stale facts can ever be returned by live retrieval, regardless of how high the cosine similarity of obsolete chunks is (empirically `0.00%` stale rate vs `95.14%` for unversioned vector RAG on `W1`).

**Operating Regime / `breaks_at` Boundary:** When key-aliasing noise $\eta > 0$ causes an update to be written under an uncanonicalized alias `k__alias_i`, the tombstone on `k` does not fire. `Adaptive-Decay-HazardGC` mitigates this via **Similarity-Band-Gated Hazard Reranking**: candidates within $\Delta_{\text{band}} = 0.22$ of $\max_j \cos(q, e_j)$ are reranked by $\exp(-\lambda_{\text{decay}}(t - t_j))$, slashing alias-induced stale errors from `12.63% -> 2.63%` (`4.80x` reduction) on `W2` and `6.42% -> 0.00%` on `W3` without allowing unrelated recent chatter to outrank valid older facts.

---

## 4. KV-Prefix Cache Amortization & Square-Root Optimal Epoch Law

### Theorem 6 (`epoch_gc_prefix_cache_amortization_bound` & `epoch_16_beats_80pct_hit_rate`)
Because Tier-2 retrieved episodic snippets ($L_{\text{ret}}$) are placed in the **uncached suffix after Tier-1 working memory**, the prefix `[System || Tier-0 Pinned || Tier-1 Working]` remains byte-identical across turns $j = 1, \dots, E-1$ of an epoch. The cached prefix tokens per epoch satisfy:
$$2 P_{\text{epoch}}(E) = 2 E L_{\text{pin}} + w E (E - 1),$$
while raw tokens per epoch satisfy $2 W_{\text{epoch}}(E) = 2 E (L_{\text{pin}} + L_{\text{ret}}) + w E (E + 1)$.
At $L_{\text{pin}} = 1{,}400, L_{\text{ret}} = 600, w = 1{,}200$:
- **$E = 16$:** $H(16) = \frac{2 \cdot 16 \cdot 1400 + 1200 \cdot 16 \cdot 15}{2 \cdot 16 \cdot 2000 + 1200 \cdot 16 \cdot 17} = \frac{332{,}800}{390{,}400} = 85.25\% > 80\%$ (Lean-checked).
- **$E = 1$ (per-turn compaction):** $H(1) = \frac{2{,}800}{6{,}400} = 43.75\% < 45\%$ (and drops to `19.95%` when the summary prefix itself is mutated every turn).

### Theorem 7 (`eoq_epoch_optimality_am_gm`)
With cached-token discount $\alpha \in (0, 1)$ and per-epoch GC distillation/re-prefill overhead $C_{\text{gc}}$, the amortized effective token cost per turn is:
$$\bar{C}(E) = \underbrace{\frac{C_{\text{gc}}}{E} + \frac{\alpha w}{2} E}_{\text{variable term}} + \alpha L_{\text{pin}} + (1 - \alpha) L_{\text{ret}} + w \left(1 - \frac{\alpha}{2}\right).$$
Let $g = \frac{\alpha w}{2}$. By the algebraic AM-GM identity (Lean-checked over $\mathbb{Z}$):
$$(C_{\text{gc}} + g E^2)^2 - 4 C_{\text{gc}} g E^2 = (C_{\text{gc}} - g E^2)^2 \ge 0 \implies \frac{C_{\text{gc}}}{E} + g E \ge 2 \sqrt{C_{\text{gc}} g},$$
with equality if and only if $g E^2 = C_{\text{gc}}$, yielding the **Square-Root Epoch Law**:
$$E^* = \sqrt{\frac{2 C_{\text{gc}}}{\alpha w}}.$$
For $C_{\text{gc}} = 15{,}000$, $\alpha = 0.10$, $w = 1{,}200$: $E^* = \sqrt{30{,}000 / 120} = \sqrt{250} \approx 15.81 \implies E_{\text{opt}} = 16$.

### Theorem 8 (`per_turn_compaction_below_r_star_suboptimal` & `hazard_gate_preserves_r_star`)
Grounded in `agentic-cache-speculation` (H100 BF16 break-even $R^* = 5.19$ turns), triggering full-prefix GC after $R < R^*$ turns incurs $R \cdot s_{\text{save}} < C_{\text{reprefill}}$ (strict net loss). Enforcing the gate $R \ge \lceil R^* \rceil$ in `Adaptive-Decay-HazardGC` guarantees $R \cdot s_{\text{save}} \ge r^* \cdot s_{\text{save}} \ge C_{\text{reprefill}}$ on every phase-boundary trigger.
