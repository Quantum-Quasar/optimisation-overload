# Graveyard: Rejected Naive Prompt Lookup & Substring Indexing Designs

Three fundamental failure modes documented and quantitatively verified in `sim.py`.

## 1. Naive `O(N * L)` Per-Token Context Rescanning for Prompt Lookup Decoding
- **Design:** On every generated token during autoregressive decoding, linearly scan the entire prompt context `C[0..N-1]` to find the longest suffix matching the generated tail.
- **Why it fails:** Total lookup cost across $Q$ generated tokens scales as $O(N \cdot Q \cdot L)$, turning speculative draft lookup into a CPU bottleneck on 16K–64K contexts.
- **Quantitative failure (`sim.py`, $Q = 128$ tokens):**
  - At $N = 4,096$: Naive scan takes **`7.652 ms`** vs **`0.0678 ms`** for SAM (**`112.9×`** slower).
  - At $N = 16,384$: Naive scan takes **`29.703 ms`** vs **`0.1024 ms`** for SAM (**`290.0×`** slower).
  - At $N = 65,536$: Naive scan takes **`124.463 ms`** vs **`0.1871 ms`** for SAM (**`665.1×`** slower).

## 2. Uncompressed Naive Suffix Trie (`O(N^2)` Memory Explosion / OOM)
- **Design:** Insert all $N$ suffixes of the prompt explicitly into a standard trie without merging `endpos`-equivalent states.
- **Why it fails:** By Theorem 2 (`sam_state_bound_vs_suffix_trie`), an uncompressed suffix trie creates up to $N(N+1)/2 + 1$ nodes, whereas a Suffix Automaton is strictly bounded by $2N - 1$ states and $3N - 4$ transitions.
- **Quantitative failure (`sim.py`, $N = 65,536$):**
  - Naive suffix trie worst-case nodes: **`2,147,516,417`** (~2.15 billion nodes $\to$ **>100 GB RAM OOM**).
  - Online Suffix Automaton on 64K code/doc prompt: **`71,033` states** (`<= 131,071`) and **`114,113` edges** (`<= 196,604`) — **>30,000× smaller**.

## 3. Omitting State Cloning in Suffix Automaton Construction (`BuggyNoCloneSAM`)
- **Design:** When extending the SAM with token $c$ and encountering state $q = \delta(p, c)$ with $\text{len}(p) + 1 < \text{len}(q)$, skip cloning $q$ and directly set $\text{link}(\text{cur}) = q$.
- **Why it fails:** Theorem 9 (`clone_preserves_length_invariant`) shows that $q$ contains substrings strictly longer than $\text{len}(p) + 1$ whose `endpos` sets do NOT include the new position. Skipping the clone merges distinct `endpos` classes and attaches invalid outgoing transitions to longer prefixes.
- **Quantitative failure (`sim.py`, minimal counterexample `"abba"`):**
  - Querying non-substring `"aba"` on `"abba"`: Correct SAM rejects `"aba"` (`False`); `BuggyNoCloneSAM` **falsely accepts `"aba"` (`True`)**, corrupting speculative draft continuations.
