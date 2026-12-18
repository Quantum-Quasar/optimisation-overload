# Ledger: FSM / CFG Grammar-Constrained Decoding Overhead (XGrammar, LLGuidance, Speculative PDA)
- **Directory:** `fsm-cfg-constrained-overhead/`
- **Audit Section(s):** `Section 4.4`
- **Verification Contract:** `python3 verify.py && pytest -q tests/test_engines.py` (`PASS` — 0 bit mismatches across 19,365,888 mask bits, 7/7 pytest pass, 13.47s runtime)
- **Last Updated:** Loop 5 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **XGrammar CI/CD Token Partitioning + Adaptive Bitmask Cache** | `[PROMISING]` | **`9.96 µs/tok`** (`92.3×` over naive) at $V=32\text{K}$ and **`41.68 µs/tok`** (`93.2×`) at $V=128\text{K}$ on recursive `json_nested`; **`7.07×`** cache compression (`201.4 KiB` vs. `1,424 KiB` dense); **`22.7 ms`** compile time; **`0.00%`** async H100 FP8 stall up to $B=64$. | **Exact** (`0` bit mismatches) | Loses edge on highly permissive/accepting expression rules (`sql_arith` `IDENT`, where CD evals spike to `~3.3K/tok` and latency rises to `3.95 ms` at $V=128\text{K}$ unless paired with prefix-state caching). |
| **LLGuidance BPE Prefix-Trie + Hash-Consed Persistent Stack + Prefix Mask Sharing** | `[PROMISING]` | **`8.85 µs/tok`** (`103.9×`) at $V=32\text{K}$ and **`96.76 µs/tok`** (`40.1×`) at $V=128\text{K}$ on `json_nested`; **beats XGrammar by `2.38×`** on recursive `sql_arith` (`1,658 µs` vs. `3,950 µs` at $V=128\text{K}$); zero per-grammar precompilation needed. | **Exact** (`0` bit mismatches) | Uncached trie alone (`2,060 µs/tok` @ 128K) slows down inside free-form `STR` spans where ~70% of $V$ is valid and pruning drops; requires prefix-state mask caching or hybrid CI bitmasks for free-string positions. |
| **Speculative $K$-Token Persistent-Stack Verify ($O(1)$ Rollback) + Grammar-Pruned Draft + Fast-Forward** | `[PROMISING]` | **`174.9 / 322.0 / 600.1 µs`** per $K=4/8/16$ draft step at $V=128\text{K}$ (`0` rollback errors); fast-forward skips **`46.3%`** (`json_flat`) and **`58.5%`** (`json_nested`) of LLM decode steps; grammar-pruned $K=8$ speculative decoding yields **`2.91×`** (and **`7.01×`** with fast-forward on nested JSON) vs. constrained AR. | **Exact** (`0` mismatches, lossless distribution) | Fast-forward gains scale with structural syntax ratio (`58.5%` on nested JSON vs. only `8.8%` on free-form SQL expressions); requires draft model to apply grammar masks during drafting. |
| **Uncached BPE Prefix-Trie Traversal (No Prefix Cache, Mixed Free-String JSON)** | `[MIXED]` | **`3.8×`** speedup on structural/enum JSON at 32K (`2.0×–2.3×` at 128K–256K), but **`2.06 ms/tok`** on mixed `json_nested` at 128K (vs. `41.7 µs` for XGrammar). | **Exact** (`0` bit mismatches) | Prefix pruning excels when valid-byte fanout is small (keys, enums, numbers) but degenerates toward $O(V)$ inside unconstrained `STR` bodies where 93/256 ASCII bytes self-loop. |
| **Naive Per-Step Full-$V$ Regex/PDA Scan** | `[NOT PROMISING]` | **`3.88 ms/tok`** (`json_nested`) to **`39.19 ms/tok`** (`sql_arith`) at $V=128\text{K}$; stalls H100 FP8 8B decode by **`+55.95%`** ($B=1$) to **`+107.72%`** ($B=32$, 8 threads) even with async overlap. | **Exact** | Linear $O(V \cdot \bar{L} \cdot S)$ per step directly exceeds GPU TPOT (`2.5 ms` on 8B FP8) and explodes linearly with batch size $B$. |
| **Synchronous Per-Token CPU-GPU Mask Barrier (No Async Overlap)** | `[NOT PROMISING]` | Adds **`+8.91%`** decode latency on H100 FP8 8B ($B=1$) and **`+5.06%`** ($B=32$) even with fast `41.7 µs` XGrammar masks (vs. **`0.00%`** with async overlap). | **Exact** | Fixed `cudaStreamSynchronize` + synchronous H2D transfer (`~180 µs`) sits on the critical path every token instead of hiding behind GPU layer compute. |
| **Uncached Ambiguous / Deeply Nested CFG PDA (No Stack-DAG Deduplication)** | `[NOT PROMISING]` | Active stack states grow strictly as $2^d$: **`4,096`** at $d=12$, **`65,536`** at $d=16$, **`262,144`** at $d=18$ (`289.2 µs` per scan step) vs. **`2`** states (`0.08 µs`) with Earley/stack-DAG deduplication. | **Exact** | Unbounded branching on ambiguous non-terminals causes exponential memory and latency blowup past TPOT by $d \ge 16\text{--}20$. |
| **Unconstrained Speculative Drafting under $>99\%$ Grammar Sparsity** | `[NOT PROMISING]` | Illegal draft token mass ($p_{\text{illegal}} = 0.65\text{--}0.85$) collapses effective acceptance $\alpha: 0.80 \to 0.28 / 0.12$, turning $K=8$ speculative decoding **net slower (`0.79×` / `0.65×`)** than constrained AR. | **Exact** (rejection sampling) | Constrained target assigns $q(x)=0$ to all grammar-violating tokens, causing near-100% rejection of unconstrained drafts at structural/enum boundaries. |

## Reusable Verified Primitives (For Other Problems)
- **`Closed-Stack CI/CD Partition Theorem`**: Maintaining an $\epsilon$-closed active PDA stack set $\mathcal{S}$ means byte-0 dispatch requires only direct outgoing byte edges of each top position $p=(r,s)$. Consequently, a token $v$ is **CI-Accept** iff a synthetic stack starting at $((r,s),)$ survives all bytes of $v$; **CD** iff it dies inside $r$ *after* hitting an accepting state of $r$ at root depth with $\ge 1$ bytes remaining; and **CI-Reject** otherwise. Reduces CD evaluation from $\sim 50\%$ to $0.5\%\text{--}5\%$ of $V$ with mathematically proven 0-bit error (`engine_cpp.cpp::XGrammarCache::compile`).
- **`Adaptive Sparse/Dense Bitmask Encoding`**: Per-position storage choosing `EMPTY` (`0 B`), `SPARSE_ACCEPT` (`4·k B` when $k < V/32$), `SPARSE_REJECT`, or `DENSE_BITSET` (`V/8 B`) cuts grammar mask cache memory by **`4.6×–7.1×`** (`201.4 KiB` vs. `1,424 KiB` at $V=128\text{K}$) with zero decompression overhead (`engine_cpp.cpp::PositionCache`).
- **`Hash-Consed Persistent Stack Arena`**: Interning immutable `(parent_id, global_pos) -> node_id` frames enables **$O(1)$ speculative fork, push, pop, and rollback** (single integer vector copy) plus $O(1)$ stack-set hashing for prefix mask sharing (`engine_cpp.cpp::StackArena`).
- **`Async Overlap Condition`**: CPU grammar mask generation adds `0.00%` end-to-end latency iff $t_{\text{tok\_D2H}} + \frac{B \cdot t_{\text{mask}}}{N_{\text{threads}}} + t_{\text{H2D}} \le T_{\text{GPU,step}}$ (`speculative_sim.py::evaluate_cpu_gpu_overlap`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)

- **`kind`:** `hardware_wall`
  - **`strategy`:** Naive per-step full-$V$ regex/PDA scan across all $V \in \{128\text{K}, 256\text{K}\}$ tokens on CPU.
  - **`breaks_at`:** Exceeds H100 FP8 8B TPOT (`2.5 ms`) even at $B=1$ (`3.88 ms/tok` on `json_nested`, `39.19 ms/tok` on `sql_arith` at $V=128\text{K}$), causing `+55.95%` ($B=1$) to `+107.72%` ($B=32$, 8 threads) GPU decode stalls.
  - **`salvage`:** Exact ground-truth oracle for unit/parity testing (`engine_ref.py::ReferencePDA` and `engine_cpp.cpp::compute_mask_naive`).
  - **`closeness`:** Only viable when $V \le 4\text{K}$ and $B=1$ on slow $>30\text{ ms}$ TPOT target models; requires CI/CD bitmask partitioning or prefix-trie pruning to scale to $V \ge 32\text{K}$.

- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Inserting a synchronous CPU-GPU mask barrier (`cudaStreamSynchronize` + synchronous H2D copy) on every decode step without async pipeline overlap.
  - **`breaks_at`:** Exposes `~180 µs` fixed sync/launch latency plus full CPU mask time on the critical path every token, adding `+8.91%` overhead on H100 FP8 8B ($B=1$, `2.5 ms` TPOT) even when mask generation is only `41.7 µs`.
  - **`salvage`:** Simpler debugging/profiling mode when measuring isolated mask latency.
  - **`closeness`:** Negligible (`<1%`) only on slow $>20\text{ ms}$ TPOT models; eliminated completely (`0.00%`) by launching next-step CPU mask generation asynchronously behind GPU layer compute.

- **`kind`:** `known_barrier`
  - **`strategy`:** Uncached recursive PDA execution on ambiguous or deeply nested CFGs without Earley/stack-DAG state deduplication.
  - **`breaks_at`:** Active stack paths double per ambiguous nesting level ($2^d$), hitting `65,536` states at $d=16$ and `262,144` states (`289.2 µs` scan overhead alone) at $d=18$, blowing past GPU TPOT by $d \approx 20$.
  - **`salvage`:** Exact derivation tree enumeration for offline grammar debugging.
  - **`closeness`:** Completely resolved by hash-consed stack-DAG / Earley item-core deduplication (`2` active states, `0.08 µs` at $d=18$).

- **`kind`:** `regime_inversion`
  - **`strategy`:** Running standard unconstrained speculative drafting ($K=8$, $\alpha_0 = 0.80$) against a grammar-constrained target model at $>99\%$ grammar sparsity.
  - **`breaks_at`:** Unconstrained draft assigns $p_{\text{illegal}} = 0.65\text{--}0.85$ to grammar-violating tokens, collapsing effective acceptance $\alpha = \alpha_0(1 - p_{\text{illegal}})$ to `0.28 / 0.12` and slowing end-to-end decode to **`0.79×` / `0.65×`** (net slower than constrained AR).
  - **`salvage`:** Target-side rejection sampling math remains exact.
  - **`closeness`:** Reverses cleanly to **`2.91×`** (and **`7.01×`** with forced-token fast-forwarding on nested JSON) once the draft model applies the `~42 µs` persistent-stack XGrammar mask during drafting.

## Open Frontier (Reductions & Next Subgoals)
- [ ] **Hybrid XGrammar CI-Bitmask + Trie-Pruned CD Sub-Tree:** On expression-heavy CFGs like `sql_arith` where `IDENT` generates `~3.3K` CD tokens per step, index `cd_tokens[p]` into a compact per-position CD trie (or combine XGrammar CI bitmasks with prefix-state caching) to drop `sql_arith` cold latency from `3.95 ms` to `<200 µs` at $V=128\text{K}$.
- [ ] **Fused GPU-Side Bitmask Application + Top-$p$ Sampling:** Pair `fsm-cfg-constrained-overhead`'s `16 KiB` adaptive bitmask with `fused-topp-xgrammar`'s sub-tile-128 fused top-$p$ kernel to eliminate the separate logit-masking HBM pass on GPU.
- [ ] **Tree-Structured Speculative Grammar Verification (EAGLE-3 + Persistent Stack):** Extend linear $K$-token persistent-stack rollback to arbitrary $W$-node speculative draft trees ($O(W)$ arena nodes, zero full-stack copies).

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Section 4.4:** `[Empirical Note — Promising]` Verified in `fsm-cfg-constrained-overhead/` (C++20, 0 bit mismatches across 19.37M mask bits): XGrammar-style $\epsilon$-closed CI/CD adaptive bitmask caching cuts recursive nested-JSON PDA mask latency by **`92.3×–93.2×`** (`9.96 µs/tok` @ 32K, `41.68 µs/tok` @ 128K, `22.7 ms` compile, `7.07×` adaptive cache compression to `201 KiB`), achieving **`0.00%`** async CPU-GPU overlap overhead on H100 FP8 up to $B=64$. Pairing persistent-stack $O(1)$ speculative rollback (`322 µs` per $K=8$ draft at 128K) with grammar-pruned drafting and deterministic forced-token fast-forwarding (`-46.3%` to `-58.5%` JSON LLM steps) yields **`2.91×–7.01×`** speedup over constrained AR.
- **Section 4.4:** `[Empirical Note — Not Promising / Falsified]` Verified in `fsm-cfg-constrained-overhead/`: (1) naive full-$V$ per-step PDA scans (`3.88–39.19 ms/tok` @ 128K) stall H100 FP8 8B decode by `+56%–108%`; (2) synchronous per-token CPU-GPU mask barriers add `+8.91%` latency even with `42 µs` masks; (3) uncached ambiguous CFGs explode as $2^d$ (`262,144` states at $d=18$ vs. `2` deduplicated); and (4) unconstrained speculative drafting under $>99\%$ grammar sparsity collapses acceptance $\alpha$ from `0.80` to `0.12–0.28`, turning net slower (**`0.65×–0.79×`** vs. AR).
