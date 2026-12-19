# Falsification Graveyard: Rejected Naive Streaming KV Designs

All quantitative failure modes below are deterministically reproduced by `sim.py` and verified by `verify.py` (32-layer GQA-8 BF16, $C = 2,048$ token ceiling, up to $T = 524,288$).

## 1. Pure Sliding Window (`S = 0, W = 2,048, A = 0`)
- **Failure Kind:** `known_barrier` / `counterexample`
- **Strategy:** Retain only the most recent $W = 2,048$ tokens with no fixed attention sinks and no global anchors.
- **Breaks At:** Any stream length $T > W = 2,048$. Once initial sink tokens $0..3$ are evicted, softmax denominator mass dumps onto local window tokens, exploding perplexity proxy from `6.500` to **`4,858.1–5,298.0`** across $T \in [8\text{K}, 512\text{K}]$ while collapsing out-of-window NIAH recall to **`0.0%`**.
- **Salvage:** $O(1)$ HBM ceiling (`256.0 MB`) and `94.27 us` decode latency hold.
- **Closeness:** Requires retaining $S \ge 4$ sink tokens to restore fluency and adding salience-routed global anchors to recover distant recall.

## 2. Sink-Only StreamingLLM (`S = 4, W = 2,044, A = 0`)
- **Failure Kind:** `known_barrier`
- **Strategy:** Keep $S = 4$ attention sinks plus a $W = 2,044$ sliding local window without any global anchor routing.
- **Breaks At:** Any out-of-window retrieval needle at distance $> 2,044$. Local fluency stabilizes (`local_mse < 1e-4`), bringing perplexity proxy from `4,858.1` down to `9.455`, but out-of-window NIAH recall collapses to **`0.0%`** across all $T \in \{8\text{K}, 32\text{K}, 128\text{K}, 512\text{K}\}$ (proved inevitable in Lean 4: `pure_sliding_window_eviction_inevitability`).
- **Salvage:** Fixed 4-token attention sink mechanism eliminates softmax collapse at arbitrary stream length.
- **Closeness:** Revived by allocating part of the bounded KV budget ($A = 1,024$) to periodic + salience-routed global anchors.

## 3. Uniform Periodic-Only Global Anchors (`S = 4, W = 1,020, A_periodic = 1,024, A_salience = 0`)
- **Failure Kind:** `counterexample`
- **Strategy:** Replace salience routing with evenly strided periodic checkpoints across $[S, T - W)$ to maintain bounded memory without tracking token salience.
- **Breaks At:** Off-stride 1-token needles at long contexts ($T = 524,288$, stride $\approx 510$): NIAH recall collapses to **`6.25%`** (`1/16` needles retained by coincidence) and perplexity proxy degrades to `9.238`.
- **Salvage:** Periodic checkpoints (`A_periodic = 256`) remain useful for coarse global background summarization when paired with a salience heap.
- **Closeness:** Requires dedicating salience-routed slots (`A_salience = 768`) to capture arbitrary off-stride high-salience spikes.

## 4. FIFO-Evicting Anchor Pool (`S = 4, W = 1,020, A_periodic = 256, A_salience = 768, policy = FIFO`)
- **Failure Kind:** `false_step`
- **Strategy:** Admit tokens exceeding a static salience threshold into the $768$-slot anchor pool and evict the oldest anchor (FIFO) when full.
- **Breaks At:** Streams where $> 768$ mid-salience distractors (`salience in [4.0, 9.0]`) arrive after early high-salience needles (`salience > 12.0`). At $T = 524,288$ with `1,200` later distractors, FIFO evicts **100%** of early needles (**`0.0%` NIAH recall**, `9.457` PPL).
- **Salvage:** Bounded $O(1)$ memory ceiling holds.
- **Closeness:** Fixed completely with $O(\log A)$ update cost by replacing FIFO with a min-salience heap (`salience_heap`), proved strictly monotonic in Lean 4 (`anchor_pool_replacement_strictly_improves`, `anchor_salience_retention_guarantee`).
