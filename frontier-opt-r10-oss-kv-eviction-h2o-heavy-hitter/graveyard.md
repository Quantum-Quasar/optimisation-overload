# Graveyard of Failed & Suboptimal KV Cache Eviction Approaches

This document records the three primary failure modes that motivate **H2O (Heavy-Hitter Oracle) Submodular Cumulative-Score KV Cache Eviction** with recency protection and score decay.

## 1. Naive FIFO / Sliding-Window-Only Eviction Destroys Early Anchor & Entity Tokens

- **Failure mechanism**: Keeping only the most recent $B$ tokens (`Sliding-Window-Only`) evicts attention sinks (positions $0 \dots 3$) and early named entities as soon as $t \ge B$. Because softmax attention in autoregressive transformers is heavily power-law skewed toward early sinks and persistent heavy-hitter tokens, evicting them strips away $>85\%$ of the true attention mass.
- **Measured collapse (`sim.py`, $T=2048, d=64$)**:
  - At $B = 128$ ($16\times$ compression): retained attention mass collapses to **13.61%**, cosine similarity drops to **0.19728**, relative L2 error explodes to **1.37139**, and heavy-hitter recall is **0.0%**.
  - At $B = 256$ ($8\times$ compression): retained mass is **14.20%**, cosine similarity is **0.18626**, relative L2 error is **1.29417**, and heavy-hitter recall is **0.0%**.
- **H2O fix**: Partitioning the bounded budget into $B_{\text{hh}} + B_{\text{rec}} = B$ preserves all persistent heavy hitters (100.0% recall) and attention sinks alongside the local window, lifting retained mass to **98.01%–98.14%** and cosine similarity to **1.00000**.

## 2. Full KV Cache $O(T)$ HBM Bandwidth Wall & $O(T^2)$ Cumulative Decode Cost

- **Failure mechanism**: Retaining the full KV history forces every decode step $t$ to stream $O(t \cdot d)$ key/value tensors from HBM (memory-bandwidth bound at low batch arithmetic intensity), resulting in $O(T^2 d)$ cumulative decode FLOPs/reads across a sequence of length $T$ and linear $O(T)$ HBM footprint that caps maximum serving batch size.
- **Formal & empirical proof**:
  - `decode_flop_and_bw_collapse` and `cumulative_decode_otb_beats_ot2` in `proofs.lean` prove exact $r\times$ per-step KV bandwidth/FLOP reduction ($2 B d$ vs $2 (r B) d$) and strict $O(T B) < O(T^2)$ cumulative decode complexity.
  - At $T = 2048$, capping the cache at $B = 128$ yields **$16\times$ peak KV compression** and **$8.26\times$ cumulative decode FLOP reduction** while maintaining **0.02043** relative L2 error and **0** formal error-bound violations.

## 3. Unnormalized Cumulative Score Bias Toward Older Tokens (Staleness Under Topic Shift)

- **Failure mechanism**: Naive H2O accumulates raw attention weights $S(i) = \sum_{\tau \le t} a_{\tau, i}$ without decay. Tokens inserted early in a long context accrue score over hundreds of steps and build an insurmountable lead, even after a mid-context topic shift renders them completely irrelevant. Newly emerging heavy hitters cannot overtake the stale early tokens before being evicted from the non-recent pool.
- **Measured impact (`run_graveyard_staleness_test`, $T=1024, B=64$, topic shift at $t=512$)**:
  - **Unnormalized (`score_decay = 1.0`)**: New heavy-hitter recall drops to **33.3%** (`0.333`) and mean retained attention mass falls to **67.37%** (`0.6737`).
  - **Exponentially decayed (`score_decay = 0.985`) + $B_{\text{rec}}$ grace window**: New heavy-hitter recall doubles to **66.7%** (`0.667`) and mean retained attention mass jumps to **83.01%** (`0.8301`), allowing fresh topic anchors to accumulate score safely inside the recent window while stale heavy hitters decay out.
