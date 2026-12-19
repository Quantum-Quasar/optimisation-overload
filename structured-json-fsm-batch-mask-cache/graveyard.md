# Graveyard: Failed & Rejected Structured Decoding Designs

All quantitative thresholds below are deterministically verified by `sim.py` (`run_graveyard_experiments`) on `V = 128,256` (Llama-3-8B BF16, 1x H100-80GB SXM, `t_gpu(B=32) = 8.60 ms/step`).

---

## 1. Naive Per-Token Full-Vocabulary Regex Scanning (`Naive-PerToken-Regex`)
- **Strategy**: At every autoregressive decode step, run regex prefix matching across all `|V|` vocabulary tokens on host CPU for each active sequence in the batch.
- **Breaks at**: `|V| >= 16K` at `B = 32` (`mask_ms = 19.00 ms/step`, `2.21x` slower than the `8.60 ms` GPU forward pass). At Llama-3 scale (`V = 128,256`), CPU masking reaches `148.70 ms/step` (`17.29x` GPU decode time), consuming `94.53%` of total batch latency (`16,988.40 ms` vs `391.23 ms` for `JumpFSM-MaskCache`) and collapsing throughput to `203.4 tok/s` (`43.42x` slower).
- **Salvage**: Precompile each FSM state's allowed token set once into a packed `uint64` bitset (`2,004` words = `16,032 B/state`) resident in GPU L2/HBM so per-step masking becomes an `O(1)` lookup + vectorized bitwise mask (`0.75%` of latency).

## 2. Ephemeral Per-Request Uncached CFG Compilation (`Uncached-PerRequest-CFG`)
- **Strategy**: Compile full Context-Free Grammar / FSM vocabulary bitsets fresh per request with no cross-request schema cache (e.g., dynamically generated one-off schemas).
- **Breaks at**: Single-use (`N = 1`) short outputs with `T <= 39` decode steps for a `120.0 ms` complex CFG compile (`per-step savings = 3.134 ms` at `B = 1`, so `ceil(120.0 / 3.134) = 39` steps needed just to break even, per Lean Theorem 9 `amortized_compile_breakeven`). Even on `nested_tool` (`21.80 ms` FSM compile), recompiling per request wastes `21.8 ms` of cold-start TTFT on every call.
- **Salvage**: Cache compiled schema bitset tables by canonical JSON-schema hash across requests (`N >= 1000` amortizes compile cost to `<0.03%` of latency), and use lazy state-level bitset population for rare cold schemas.

## 3. Unconstrained Sampling + Validation Retry Loop (`Unconstrained-Retry-Loop`)
- **Strategy**: Skip grammar masking completely to get `0.00%` masking overhead, validate with `json.loads` + schema check after EOS, and re-run failed requests in a retry loop.
- **Breaks at**: Single-shot validity dropping below `85%` (nested schemas of depth `D >= 2`). Verified in `sim.py` across 500–1,000 trials:
  - `flat_api` (`D=1`): `83.4%` single-shot valid -> `1.18x` mean attempts, `3.0x` p99 latency multiplier.
  - `nested_tool` (`D=2`): `61.8%` single-shot valid -> `1.62x` mean attempts, `5.0x` p99 latency multiplier.
  - `deep_array` (`D=3`): `50.8%` single-shot valid -> `1.98x` mean attempts, `7.0x` p99 latency multiplier.
  Even without retries, raw valid-token throughput is `2,296.5 valid tok/s` (`3.85x` slower than `JumpFSM-MaskCache`'s `8,833.6 valid tok/s`).
- **Salvage**: Enforce exact FSM bitset masks (`100.0%` single-shot validity, `0` retries) and recover more than the masking cost via deterministic jump-forward skipping.

## 4. Naive String-Concatenation Jump-Forward Without BPE Boundary Alignment
- **Strategy**: Fast-forward deterministic JSON boilerplate (e.g., `": "` or `", "`) by appending raw character-split tokens (`":"` + `" "`) directly into the token stream without aligning to the model's BPE merge vocabulary.
- **Breaks at**: Any structural delimiter whose canonical BPE tokenization is a merged multi-character token (e.g., `": "` -> `[8]` vs naive split `":"` + `" "` -> `[4, 7]`). Verified in `sim.py` (`g4_bpe_boundary_drift`): `decoded_text_identical = True` yet `token_ids_diverged = True` (`[8] != [4, 7]`), causing `100%` KV-cache prefix misalignment and out-of-distribution logprob degradation on subsequent generated values.
- **Salvage**: Compile the FSM transition graph directly over canonical BPE vocabulary token IDs (`SchemaFSM`) so every jump-forward chain emits the exact canonical token IDs proved equivalent to step-by-step masked decoding (Lean Theorems 3 & 4).
