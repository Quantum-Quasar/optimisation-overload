# FSM / CFG Grammar-Constrained Decoding Overhead Lab (Audit Sec 4.4)

Deterministic C++20/Python benchmark and exactness verification suite quantifying CPU mask-generation overhead, cache compression, vocabulary scaling ($V = 32\text{K} \to 128\text{K} \to 256\text{K}$), speculative multi-token PDA verification with $O(1)$ persistent-stack rollback, forced-token fast-forwarding, and CPU-GPU overlap across **Outlines-style FSMs**, **XGrammar CI/CD adaptive bitmasks**, and **LLGuidance BPE prefix-trie traversal**.

## Architecture

| File | Role |
| :--- | :--- |
| `vocab.py` | Deterministic realistic byte-level BPE vocabulary generator ($V \in \{32\text{K}, 128\text{K}, 256\text{K}\}$) with full 256-byte completeness and heavy prefix sharing. |
| `grammars.py` | Rule-FSM Pushdown Automaton (RPDA) compiler for `json_flat` (FSM/DFA), `json_nested` (recursive CFG/PDA), and `sql_arith` (recursive SQL `WHERE` + parenthesized arithmetic/boolean CFG). |
| `engine_ref.py` | Pure-Python ground-truth RPDA oracle for bit-exact mask and forced-prefix verification. |
| `engine_cpp.cpp` | C++20 engine implementing Naive full-$V$ scan, XGrammar CI/CD Adaptive Bitmask Cache, LLGuidance BPE Prefix-Trie DFS with hash-consed persistent stack arena & prefix mask sharing, speculative $K$-token fork/verify/rollback, fast-forward detector, and ambiguous CFG state-explosion stress test. |
| `cpp_bridge.py` | On-the-fly `g++ -O3 -std=c++20 -march=native` compiler into a private temp directory with automatic cleanup (zero compiled binaries left in repo). |
| `speculative_sim.py` | CPU-GPU async overlap vs. synchronous barrier model, exact forced-prefix step reduction measurer, and speculative acceptance-rate collapse analysis at $>99\%$ grammar sparsity. |
| `verify.py` | Deterministic `<20s` end-to-end verification & benchmark harness. |
| `tests/test_engines.py` | `pytest` unit & exactness parity suite (7 tests). |

## Verified Headline Results (Intel Xeon Platinum 8481C, 0 Bit Mismatches across 19.37M Bits)

### 1. FSM vs. Recursive CFG/PDA Mask Generation ($V = 32\text{K}$ and $V = 128\text{K}$)

| Grammar | $V$ | Compile | Adaptive / Dense Cache | Naive (µs/tok) | XGrammar (µs/tok) | Trie Uncached (µs/tok) | Trie + Prefix Cache (µs/tok) | XGrammar Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `json_flat` (FSM) | 32K | 5.54 ms | 101.5 / 432.0 KiB (`4.3×`) | 1,154.2 | **14.83** | 426.6 | **9.95** | **77.8×** |
| `json_nested` (PDA) | 32K | 4.69 ms | 52.5 / 356.0 KiB (`6.8×`) | 919.4 | **9.96** | 292.7 | **8.85** | **92.3×** |
| `sql_arith` (PDA) | 32K | 8.43 ms | 133.3 / 212.0 KiB (`1.6×`) | 8,785.7 | 882.46 | 3,680.7 | **223.83** | **10.0×** |
| `json_flat` (FSM) | 128K | 26.98 ms | 378.1 / 1,728.0 KiB (`4.6×`) | 4,571.8 | **56.36** | 2,644.1 | 85.44 | **81.1×** |
| `json_nested` (PDA) | 128K | 22.66 ms | 201.4 / 1,424.0 KiB (`7.1×`) | 3,882.8 | **41.68** | 2,059.8 | 96.76 | **93.2×** |
| `sql_arith` (PDA) | 128K | 39.71 ms | 526.1 / 848.0 KiB (`1.6×`) | 39,191.4 | 3,950.24 | 15,927.3 | **1,658.34** | **9.9×** |

### 2. Speculative Multi-Token Verification, Fast-Forward & CPU-GPU Overlap ($V = 128\text{K}$)
- **Persistent-Stack Speculative Verify + $O(1)$ Rollback (`json_nested`, XGrammar):** `174.9 µs` ($K=4$), `322.0 µs` ($K=8$), `600.1 µs` ($K=16$) per draft step — completely hidden inside a single 70B target verify pass (`11.0 ms`).
- **Fast-Forward Deterministic Structural Tokens:** Cuts LLM forward passes by **`-46.3%`** on `json_flat` (`41 -> 22` steps), **`-58.5%`** on `json_nested` (`106 -> 44` steps), and **`-8.8%`** on `sql_arith` (`34 -> 31` steps).
- **Async CPU-GPU Overlap vs. Sync Barrier:** Async XGrammar achieves **`0.00%`** decode overhead on H100 FP8 8B ($B=1, 32$) and 70B ($B=64$), whereas naive full-$V$ scan stalls decode by **`+55.95%` to `+107.72%`** and synchronous per-token CPU-GPU barriers add **`+8.91%`** overhead even with a 42 µs mask engine.

### 3. Falsified `[NOT PROMISING]` Dead Ends
1. **Naive per-step full-$V$ regex/PDA scan:** `3.88 ms/tok` (`json_nested`) to `39.19 ms/tok` (`sql_arith`) at $V=128\text{K}$ — exceeds H100 FP8 8B TPOT (`2.5 ms`) and stalls serving by `56%–108%+`.
2. **Synchronous per-token CPU-GPU mask barriers:** Exposes fixed `cudaStreamSynchronize` + H2D latency (`+8.91%` overhead at 2.5 ms TPOT even when mask generation is 42 µs).
3. **Uncached ambiguous / deeply nested CFG PDA:** Exponential $2^d$ active stack explosion (`262,144` states at $d=18$ vs. `2` states with stack-DAG deduplication).
4. **Unconstrained speculative drafting under $>99\%$ grammar sparsity:** Illegal draft mass ($p_{\text{illegal}} = 0.65\text{--}0.85$) collapses acceptance $\alpha: 0.80 \to 0.28 / 0.12$, turning speculative decoding net slower (**`0.79×` / `0.65×`** vs. AR). Grammar-pruned drafting restores **`2.91×`**, and adding fast-forward reaches **`7.01×`** on nested JSON.

## Reproduce

```bash
python3 verify.py
pytest -v tests/test_engines.py
```
