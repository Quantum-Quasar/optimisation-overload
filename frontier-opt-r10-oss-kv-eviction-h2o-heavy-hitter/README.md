# H2O (Heavy-Hitter Oracle) Submodular Cumulative-Score KV Cache Eviction

Self-contained frontier algorithmic optimization lab inspired by [`FMInference/H2O`](https://github.com/FMInference/H2O) (Zhang et al., NeurIPS 2023).

## Core Algorithmic Insight

Transformer attention maps follow steep power-law (Zipfian) sparsity: a small set of early attention sinks, persistent heavy-hitter entity tokens, and recent local tokens carry $>95\text{–}98\%$ of total softmax attention mass. **H2O** replaces unbounded $O(T)$ KV caches with a strictly bounded $O(B)$ cache partitioned into:

- **$B_{\text{hh}}$ Heavy-Hitter slots**: tokens with the highest cumulative (exponentially decayed) attention scores across prior decoding steps, selected greedily via a dynamic submodular eviction policy.
- **$B_{\text{rec}}$ Recent sliding-window slots**: the most recent $B_{\text{rec}}$ tokens, preserving local syntactic coherence and providing a grace period for newly emerging heavy hitters to accumulate score.

This collapses peak KV memory and per-step decode attention FLOPs/HBM bandwidth from $O(T d)$ to $O(B d)$ ($8\times\text{–}16\times$ at $T=2048, B \in \{256, 128\}$) while satisfying the exact formal attention output error bound:

$$\|o_{\text{full}} - o_{\text{evict}}\| \le 2 \varepsilon \max_{j \le t} \|v_j\|$$

where $\varepsilon = 1 - \sum_{j \in K_t} p_{\text{full}, j}$ is the evicted attention mass.

## Formal Verification (`proofs.lean`)

Pure Lean 4 (`Init` only — **zero `Mathlib`**, **zero `sorry`**, **zero custom axioms**), verified cleanly via `/home/spark/.elan/bin/lean proofs.lean` (**13 theorems**):

1. `h2o_step_budget_invariant` — Single-step eviction preserves $|K_{t+1}| \le B_{\text{hh}} + B_{\text{rec}}$.
2. `h2o_inductive_o1_memory_bound` — By induction over all decode steps $t$, $|K_t| \le B_{\text{hh}} + B_{\text{rec}}$ ($O(1)$ memory w.r.t. $T$).
3. `h2o_exact_equivalence_under_budget` — For $t \le B_{\text{hh}} + B_{\text{rec}}$, zero tokens are evicted and cache size equals $t$.
4. `greedy_swap_optimality` — Swapping a lower-score token for a higher-score token never decreases retained cumulative mass.
5. `greedy_top_hh_maximizes_retained_mass` — Top-$B_{\text{hh}}$ selection dominates any alternative subset of equal cardinality.
6. `maximizing_retained_minimizes_evicted` — Maximizing retained mass $R$ simultaneously minimizes evicted mass $\varepsilon = W - R$.
7. `attention_output_l1_error_bound` — Exact scaled output error bound: $\text{err}_{\text{total}} \le 2 E V_{\max}$.
8. `zero_evicted_mass_exact_output` — Zero evicted mass implies exact zero output error.
9. `decode_flop_and_bw_collapse` — Exact $r\times$ per-step decode FLOP & KV-bandwidth reduction ($2 B d$ vs $2 (r B) d$).
10. `cumulative_decode_otb_beats_ot2` — Strict cumulative decode complexity collapse $T B < T^2$ for $B < T$.
11. `submodular_diminishing_marginal_gain` — Monotone diminishing marginal coverage gain under token overlap.
12. `h2o_split_preserves_hh_and_recent` — Non-degenerate budget split preserves both heavy-hitter and recent tiers.
13. `kv_slot_savings_exact` — Exact KV slot savings identity $B + (r - 1) B = r B$.

## Benchmark Results (`sim.py`, $T = 2048, d = 64$)

### Budget $B = 128$ ($16\times$ Peak KV Compression, $8.26\times$ Cumulative FLOP Reduction)

| Policy | MaxK | Retained Mass | Cosine Sim | Rel-L2 Err | HH Recall | Bound Violations |
|---|---:|---:|---:|---:|---:|---:|
| Full-KV | 2048 | 100.00% | 1.00000 | 0.00000 | 100.0% | 0 |
| Sliding-Window-Only | 128 | 13.61% | 0.19728 | 1.37139 | 0.0% | 0 |
| Random-Eviction | 128 | 16.39% | 0.21579 | 1.34440 | 0.0% | 0 |
| **H2O-HeavyHitter** | **128** | **98.01%** | **1.00000** | **0.02043** | **100.0%** | **0** |

### Budget $B = 256$ ($8\times$ Peak KV Compression, $4.27\times$ Cumulative FLOP Reduction)

| Policy | MaxK | Retained Mass | Cosine Sim | Rel-L2 Err | HH Recall | Bound Violations |
|---|---:|---:|---:|---:|---:|---:|
| Full-KV | 2048 | 100.00% | 1.00000 | 0.00000 | 100.0% | 0 |
| Sliding-Window-Only | 256 | 14.20% | 0.18626 | 1.29417 | 0.0% | 0 |
| Random-Eviction | 256 | 22.77% | 0.28474 | 1.18639 | 2.8% | 0 |
| **H2O-HeavyHitter** | **256** | **98.14%** | **1.00000** | **0.01902** | **100.0%** | **0** |

### Topic-Shift Staleness (Graveyard #3, $T=1024, B=64$)
- **Unnormalized (`decay = 1.0`)**: New heavy-hitter recall `33.3%`, retained mass `67.37%`.
- **Decayed (`decay = 0.985`)**: New heavy-hitter recall `66.7%`, retained mass `83.01%`.

## Reproducing

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
