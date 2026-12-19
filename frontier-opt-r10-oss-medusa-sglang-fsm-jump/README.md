# `frontier-opt-r10-oss-medusa-sglang-fsm-jump`: SGLang Compressed-FSM Jump-Forward Decoding

## OSS Extraction & Technical Overview

Inspired by **[`sgl-project/sglang`](https://github.com/sgl-project/sglang)** Compressed Finite-State Machine (FSM) Jump-Forward Structured Decoding:
- In constrained JSON/regex decoding, whenever the schema DFA is in a **singular state** `s` (`|valid(s)| == 1`), logit masking sets all other tokens to $-\infty$, forcing $P(a \mid s) = 1$ regardless of the LLM's logits.
- **Singular-Edge Path Compression (`compress_dfa`)** collapses every maximal chain of singular states into a single deterministic jump `(jumped_span, target_state)` — covering not only JSON boilerplate (`{"type": "function", ...}`) but also unambiguous enum suffixes (`get_weather` after `g`, `celsius` after `c`, `true` after `t`).
- **Retokenize-and-Prefill:** On a jump, the engine emits the entire deterministic span with **ZERO autoregressive LLM forward passes**, retokenizes across the BPE boundary (`retokenize_after_jump`) to preserve canonical token IDs, and updates the KV cache in a single fast compute-bound batched prefill pass.

## Formal Lean 4 Theorem Inventory (`proofs.lean`)

14 machine-checked theorems in pure Lean 4 core (`Init` only — zero `import Mathlib`, zero `sorry`, zero custom `axiom`s):

| # | Theorem | Formal Guarantee |
|---|---|---|
| 1 | `singular_transition_unique_token` | `valid s = [(a, s')]` implies any valid edge `(b, s2)` equals `(a, s')` |
| 2 | `singular_distribution_invariance` | Masked valid mass at singular state equals `w a` (`P(a \| s) = 1` invariant to logits) |
| 3 | `singular_chain_sound_exec` | Every compressed `SingularChain` is a valid step-by-step `Exec` |
| 4 | `singular_chain_deterministic_unique` | Equal-length singular chains from `s` emit bit-exact identical tokens & states |
| 5 | `singular_chain_concat` | Composition of singular chains preserves exact concatenated emission |
| 6 | `jump_exec_implies_step_exec` | Every `JumpExec` emits the exact same valid trace as step-by-step `Exec` |
| 7 | `exec_every_token_in_schema` | Zero-mask soundness: every emitted token is backed by a valid DFA edge |
| 8 | `forward_pass_reduction_exact` | `N_jump = N_total - N_singular < N_total` whenever `0 < N_singular <= N_total` |
| 9 | `forward_pass_reduction_2x_threshold` | `N_total <= 2 * N_singular` guarantees `>= 2x` forward-pass reduction |
| 10 | `forward_pass_reduction_3x_threshold` | `2 * N_total <= 3 * N_singular` guarantees `>= 3x` forward-pass reduction |
| 11 | `jump_exec_fp_le_token_count` | `fp <= ts.length` for every `JumpExec` (never worse than naive) |
| 12 | `jump_exec_strictly_fewer_fps_on_jump` | Any non-empty jump guarantees strictly fewer forward passes `fp < ts.length` |
| 13 | `prefill_vs_decode_latency_speedup` | Batched prefill strictly lowers latency when `t_pf + k * t_tok < k * t_dec` |
| 14 | `retokenization_string_concat_assoc` | Canonical string concatenation across jump seams is strictly associative |

## Verified Benchmarks (`decode = 18 ms/tok`, `prefill = 1.5 ms + 0.12 ms/char`)

| JSON Schema | Bit-Exact | Canonical BPE | Valid JSON | Forward Passes (Naive -> Jump) | FP Reduction | Jumped Chars | Latency (Naive -> Jump) | Latency Speedup |
|---|:---:|:---:|:---:|---:|---:|---:|---:|---:|
| `user_profile` | PASS | PASS | PASS | `102 -> 22` | **`4.64x`** | `80 / 102` (8 jumps) | `1836.0 -> 417.6 ms` | **`4.40x`** |
| `tool_call` | PASS | PASS | PASS | `142 -> 11` | **`12.91x`** | `131 / 142` (5 jumps) | `2556.0 -> 221.2 ms` | **`11.55x`** |
| `invoice_record` | PASS | PASS | PASS | `135 -> 21` | **`6.43x`** | `114 / 135` (7 jumps) | `2430.0 -> 402.2 ms` | **`6.04x`** |

## Reproduction Commands

```bash
cd /working_dir/c_2864d5da31771b45/optimisation-overload/frontier-opt-r10-oss-medusa-sglang-fsm-jump
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
