# Graveyard: Rejected Naive LLM Serving Front-End Designs

Three orthogonal front-end bottlenecks eliminated by the 3-way compounded pipeline (`sim.py`, 4-turn code-editing workload across $N = 2048 \dots 8192$ tokens).

## 1. Naive `O(N^2)` BPE Tokenization Rescanning
- **Design:** On every BPE merge step, linearly scan the entire token array to find the lowest-rank adjacent pair and splice it in place (`del tokens[idx + 1]`).
- **Why it fails:** Each of the $O(N)$ merges scans $O(N)$ tokens, causing quadratic $O(N^2)$ tokenization latency that dominates CPU front-end time on 4K–8K+ prompts.
- **Quantitative failure (`sim.py`, $N = 8192$):**
  - Naive `O(N^2)` BPE is **`411.0×` slower** than `O(N log N)` Heap + Doubly-Linked-List BPE (contributing `>13,400 ms` across 4 turns vs `<35 ms` for Heap-BPE) while producing **100% bit-exact identical token IDs**.

## 2. Recomputing Shared System-Prompt & Multi-Turn KV Cache on Every Turn
- **Design:** Run full prefill over the entire concatenated conversation history (`system_prompt ++ turn_1 ++ ... ++ turn_t`) on every agentic turn without a Radix-Tree prefix cache.
- **Why it fails:** By Theorem 5 (`causal_prefix_soundness`), causal attention states on any shared prefix $P$ are bit-identical across all continuations. Re-prefilling $P$ on every turn wastes $(T - 1) |P|$ prefill tokens (Theorem 8).
- **Quantitative failure (`sim.py`, 4 turns, $N = 8192$):**
  - Full re-prefill computes **`74.97%` redundant prefill tokens** (`~35,000+` tokens vs `~8,800` new tokens with `RadixKVPrefixCache`).

## 3. Brute-Force `O(N * L)` Prompt Lookup Scanning & Pure Autoregressive Decode
- **Design:** Either run plain token-by-token autoregressive decoding (`1` token per GPU forward step) or perform naive $O(N \cdot L)$ substring scanning across the prompt on every generated token.
- **Why it fails:** Plain autoregressive decoding wastes GPU forward passes re-generating repeated code spans verbatim; naive $O(N \cdot L)$ lookup scanning introduces $O(N \cdot Q)$ CPU stalls on long contexts.
- **Quantitative failure (`sim.py`, 4 turns, $N = 8192$):**
  - Plain autoregressive decoding requires **`2.84×`–`3.24×` more GPU forward steps** than lossless online `O(N)` Suffix Automaton PLD (`draft_k = 6`), which verifies repeated code spans in parallel with `0` match mismatches and `O(1)` amortized lookup time per token.
