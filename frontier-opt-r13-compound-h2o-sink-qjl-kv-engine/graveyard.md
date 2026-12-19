# Graveyard: Failed & Naive Long-Context KV-Cache Approaches

### 1. Full FP16 KV Cache (`O(T)` Linear RAM Explosion -> Long-Context OOM)
- **Failure Mode:** Storing every token's Key/Value pair in FP16 scales linearly with context length $T$: for Llama-3-70B (80 layers, 8 KV heads, $d = 128$, FP16 K+V), a single `1M`-token sequence requires **`~320 GB` of KV-cache HBM** — exceeding an entire 4×H100 node before batching a second user!
- **Root Cause:** Softmax attention is overwhelmingly sparse (~95%+ of tokens in long contexts carry near-zero attention mass), yet dense KV caching pays 16 bits/dim for every dead token.
- **Resolution:** Evict dead zero-mass tokens via the H2O heavy-hitter oracle while pinning only `S_sink` permanent sinks and `B_rec` recent tokens, collapsing memory to strictly `O(1)` as $T \to \infty$.

### 2. Naive Sliding-Window Eviction (Catastrophic Attention-Sink & Long-Range Collapse)
- **Failure Mode:** Keeping only the most recent `W` tokens immediately evicts the initial Attention Sink tokens (`[0, S_sink)`) once $T > W$. Because softmax weights must sum to `1`, the model relies on initial tokens as "probability dumps" for excess mass; evicting them causes perplexity to explode (`> 1000+`) and attention outputs to diverge sharply from full-context attention (`cosine_sim` plunges by `> 0.30–0.50`). It also permanently erases early instructions/entities (heavy hitters).
- **Root Cause:** Conflating recency with importance and ignoring the structural role of initial attention sinks and RoPE OOD position drift.
- **Resolution:** Permanently pin `S_sink` tokens in FP16, retain top-`B_hh` Heavy Hitters in `[S_sink, T - B_rec)`, and assign contiguous bounded in-cache RoPE positions `[0, S_sink + B_hh + B_rec)`.

### 3. Biased 1-Bit Coordinate Sign Rounding (Without QJL JL-Projection)
- **Failure Mode:** Compressing keys directly via `k_hat = (||k|| / sqrt(d)) * sign(k)` introduces severe, systematic inner-product bias whenever keys are anisotropic or have outlier channels (standard in LLMs!). Because `sign(k)` snaps every coordinate to the hypercube corners `{-1, +1}^d`, `E[<q, k_hat>] != <q, k>`, systematically distorting softmax logits and misranking heavy hitters.
- **Root Cause:** Coordinate-wise sign quantization is NOT rotationally invariant and has non-zero expected error on skewed vectors.
- **Resolution:** Apply **QJL (Quantized Johnson-Lindenstrauss)** random Gaussian projection `z_k = sign(S @ r_k)` with exact scaling $\sqrt{\frac{\pi}{2}} \frac{\|r_k\|_2}{d} \langle S q, z_k \rangle$, which is provably unbiased ($\mathbb{E}[\widehat{\langle q, k \rangle}] = \langle q, k \rangle$) while still packing keys into exact `1` bit/dim + 1 FP16 norm (`144` bits/key at `d = 128`).
