# Non-Parametric Suffix-Automaton & Corpus-Retrieval Speculative Decoding (REST/PLD++)

## Problem Statement
Neural speculative decoding requires training, hosting, and synchronizing a separate draft model in GPU HBM. Non-parametric retrieval-augmented speculative decoding (REST/PLD++) drafts directly from conversation history and indexed corpora with **zero draft GPU VRAM**, provided it solves three failure modes: (1) $O(T \cdot \gamma)$ brute-force prompt scanning overhead at long context; (2) lossy greedy acceptance violating target distribution exactness; and (3) unbounded draft length $\gamma$ causing net slowdowns on novel text.

## Pathways Tested
- **Algo 1 (`SuffixAutomatonPLDPlus`)**: Online linear-time Suffix Automaton ($O(1)$ amortized transition, $\le 2n-1$ states) + exact lossless rejection sampling (`TVD = 0`).
- **Algo 2 (`CorpusTrieRESTSpecDecoder`)**: Hash-indexed compressed corpus suffix trie with $O(1)$ edge transitions, top-$B$ frequency-weighted tree drafting, and exact lossless verification.
- **F1 (`LinearScanPromptLookup`)**: Brute-force $O(T \cdot |q|)$ backward scan over $T=4096$ context history.
- **F2 (`LossyGreedySuffixAccept`)**: Blindly accepting retrieved tokens with $p_{\text{target}}(x) \ge 0.05$ without rejection sampling.
- **F3 (`UnboundedDraftLengthGamma`)**: Speculating $\gamma = 32$ blindly on low-acceptance novel text ($\alpha = 0.25$).

## Headline Quantitative Results ($T=4096$, 20 suffix queries, $\gamma=5$, $B=2$)
| Pathway | Lookup Ops | Exact TVD | Expected Speedup | Draft VRAM | Status |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **Algo 1: `SuffixAutomatonPLDPlus`** | `160` (**510.4x** fewer vs F1) | `6.94e-18` (exact 0) | `3.074x` | `0 B` | Exact |
| **Algo 2: `CorpusTrieRESTSpecDecoder`** | `13` (top-2 tree) | `6.94e-18` (exact 0) | `3.074x` | `0 B` | Exact |
| **F1: `LinearScanPromptLookup`** | `81,660` | `0.0` | bottlenecked | `0 B` | $O(T)$ CPU wall |
| **F2: `LossyGreedySuffixAccept`** | `160` | **`0.6200`** | — | `0 B` | **Corrupted** |
| **F3: `UnboundedDraftLengthGamma`** | — | `0.0` | **`0.457x`** | `0 B` | **Net slowdown** |

## Reproduction
```bash
/usr/bin/lean retrieval-augmented-spec-decoding/proofs.lean
python3 retrieval-augmented-spec-decoding/verify.py
pytest -q retrieval-augmented-spec-decoding/
```
