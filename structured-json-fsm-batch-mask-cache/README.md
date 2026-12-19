# Batched FSM/CFG Vocabulary Mask Caching & Jump-Forward Decoding (`JumpFSM-MaskCache`)

**Wave 32 Research Lab** — Precompiled `uint64` bitset vocabulary masks (`V = 128,256`, `2,004` words = `16,032 B/state`) combined with BPE-aligned single-transition jump-forward skipping for structured JSON schema decoding on 1x H100-80GB SXM (Llama-3-8B BF16).

## Architecture Overview
1. **Precompiled Bitset Mask Cache**: Compiles each JSON-schema FSM state's valid outgoing token set once into a packed `uint64` bitset (`16,032 B/state`; `0.73–2.05 MB` per schema, fitting inside H100's 50 MB L2 cache), turning per-step masking from an `O(|V|)` CPU scan into an `O(1)` lookup + vectorized GPU bitwise mask (`0.75%` of batch latency at `B = 32`).
2. **BPE-Aligned Deterministic Jump-Forward**: Compresses maximal single-transition chains (`out_degree == 1`, e.g., JSON keys, punctuation, fixed schema version literals) into a precompiled `jump_table` over canonical BPE token IDs, replacing `58.6%–61.7%` of autoregressive decode steps with batched KV-cache chunk prefills while preserving bit-for-bit exact token equivalence (`0` mismatches).

## Lean 4 Formal Theorem Inventory (`proofs.lean`)
Verified with `/home/spark/.elan/bin/lean proofs.lean` (**10 pure `Init` theorems**, zero `Mathlib`, zero `sorry`, zero custom axioms):
1. `masked_step_preserves_validity` — Single-step grammar validity under an exact vocabulary bitset mask.
2. `constrained_trace_valid` — Inductive 100% grammar validity preservation across arbitrary-length masked traces.
3. `jump_forward_exact_equivalence` — Single-step jump-forward forced token equals any masked LLM token and target state.
4. `jump_chain_exact_equivalence` — Inductive multi-token jump-forward chain exact output and final-state equivalence.
5. `bitset_lookup_beats_vocab_scan` — `O(1)` cached bitset lookup strictly reduces batched masking work vs `O(|V|)` scan.
6. `decode_step_conservation` — Exact step conservation `F + J = T` and reduction `F <= T` under jump-forward.
7. `decode_step_reduction_ratio` — Threshold `k * J >= (k - 1) * T -> k * (T - J) <= T` (e.g., `>=50%` jumped -> `>=2x` fewer forward steps).
8. `batch_mask_cache_memory_and_indexing` — Cache footprint monotonicity `S' * ceil(V/64) * 8 <= M_budget` and safe word indexing `tok / 64 < bitsetWords V`.
9. `amortized_compile_breakeven` — Precompilation amortization break-even condition `C_compile <= N * T * (c_uncached - c_cached)`.
10. `unconstrained_validity_strictly_worse` — Strict valid-output dominance over unconstrained sampling whenever `E >= 1`.

## Verified Headline Metrics (`nested_tool`, `V = 128,256`, Batch = 32)

| Method | Valid JSON % | LLM Steps / Total | Jump % | Batch Latency (ms) | Mask Overhead % | Valid Throughput (tok/s) | Speedup vs Baseline |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **JumpFSM-MaskCache** | **100.0%** | **42 / 108** | **61.1%** | **391.23** | **0.75%** | **8,833.6** | **1.00x (Ours)** |
| Uncached-FSM | 100.0% | 108 / 108 | 0.0% | 2,440.80 | 61.95% | 1,415.9 | 6.24x faster |
| Naive-PerToken-Regex | 100.0% | 108 / 108 | 0.0% | 16,988.40 | 94.53% | 203.4 | 43.42x faster |
| Unconstrained-Sampling | 61.7% | 108 / 108 | 0.0% | 928.80 | 0.00% | 2,296.5 | 3.85x faster |

### Schema & Batch Sweeps (`JumpFSM-MaskCache`, `0` Equivalence Mismatches, `100.0%` Valid)
- **Schemas (`B = 32`)**: `flat_api` `8,928.2 tok/s` (`61.7%` jump, `751.5 KB` cache, `6.31x` vs Uncached, `43.89x` vs Regex, `2.93x` vs Unconstrained); `nested_tool` `8,833.6 tok/s` (`61.1%` jump, `1,706.5 KB` cache); `deep_array` `8,361.5 tok/s` (`58.6%` jump, `2,097.9 KB` cache, `5.91x` vs Uncached, `41.10x` vs Regex, `3.94x` vs Unconstrained at `57.0%` valid).
- **Batches (`nested_tool`)**: `B=1` `404.8 tok/s` (`10.03x` vs Regex), `B=8` `2,929.9 tok/s` (`20.03x` vs Regex), `B=32` `8,833.6 tok/s` (`43.42x` vs Regex), `B=64` `13,300.3 tok/s` (`61.12x` vs Regex, `7.52x` vs Uncached).

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
