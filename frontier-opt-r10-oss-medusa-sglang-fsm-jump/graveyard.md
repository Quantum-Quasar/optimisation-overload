# Graveyard of Failed & Rejected Structured Decoding Designs (`SGLang Compressed-FSM`)

Each rejected design below was quantitatively evaluated in `sim.py` across `user_profile`, `tool_call`, and `invoice_record` JSON schemas and formally bounded in `proofs.lean`.

## 1. Naive Token-by-Token Constrained Masking (`decode_naive_constrained`)
- **Failure Mode:** Runs a full memory-bandwidth-bound LLM forward pass on every single deterministic JSON boilerplate character (`{"type": "function", "function": {"name": "`, `", "arguments": {"location": "`, `}}}`) even when logit masking forces `P(a | s) = 1.0`.
- **Exact Quantitative Breakpoint (`breaks_at`):** Breaks on every schema containing `>= 50%` deterministic structural spans (Theorem `forward_pass_reduction_2x_threshold`).
- **Measured Failure Metrics:**
  - `user_profile`: wastes **`80 / 102`** (`78.4%`) LLM forward passes (`1836.0 ms` vs `417.6 ms`, **`4.40x` slower**).
  - `invoice_record`: wastes **`114 / 135`** (`84.4%`) LLM forward passes (`2430.0 ms` vs `402.2 ms`, **`6.04x` slower**).
  - `tool_call`: wastes **`131 / 142`** (`92.3%`) LLM forward passes (`2556.0 ms` vs `221.2 ms`, **`11.55x` slower**).

## 2. Raw Character/Span Jump Without BPE Retokenization
- **Failure Mode:** Appending `bpe_encode(jumped_span)` directly onto `prefix_tokens` splits multi-character BPE merges that cross the jump boundary (e.g., `"` at the end of a key + `: "` at the start of the jumped delimiter fails to merge into `": "`), causing out-of-distribution token IDs in the LLM's KV cache and degrading downstream sampling quality!
- **Exact Quantitative Breakpoint (`breaks_at`):** Breaks immediately on the first jump seam adjacent to a multi-char BPE token (`test_bpe_retokenization_prevents_boundary_mismatch`: `raw_concat != canonical`).
- **Why SGLang Retokenize-and-Prefill Wins:** Reconstructing the canonical string across the boundary and re-encoding (`retokenize_after_jump`) before batched KV prefill restores 100% canonical BPE token IDs (`canonical_bpe_match = True` on 30/30 schema-seed runs).

## 3. Jumping Without KV-Cache Prefill of Jumped Tokens
- **Failure Mode:** Emitting jumped tokens to the output buffer without feeding their retokenized IDs through a fast batched prefill pass leaves the model's KV cache blind to the emitted keys/delimiters, causing incoherent field values on the next branching state.
- **Why Batched Prefill Wins:** Compute-bound batched prefill of `k` jumped tokens costs only `1.5 ms + 0.12 ms * k` (`< 3 ms` for a 12-char jump) vs `18.0 ms * k` (`216 ms`) for token-by-token decode — preserving exact KV state at `< 2%` of the decode latency (Theorem `prefill_vs_decode_latency_speedup`).
