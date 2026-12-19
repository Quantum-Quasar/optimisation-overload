# Falsification Graveyard — `frontier-opt-r7-ans-asymmetric-numeral-entropy`

Documented failed/naive designs with exact quantitative failure modes.

## 1. Coarse Frequency Quantization (`M = 32` Instead of `M = 4096`)
- **Failure Mode:** Rounding symbol probabilities to a small denominator `M = 32` forces every rare active symbol in a 16-level sparse KV-cache to occupy at least `1/32 = 3.125%` probability mass, distorting the code lengths via KL divergence $D_{\text{KL}}(p \| \hat{p})$.
- **Quantitative Impact:** Verified in `sim.py`: on `sparse_int4_kv_cache`, `M = 32` adds **`+0.4711` bits/symbol** of KL overhead (`785×` worse than `M = 4096`'s `+0.0006` bits/sym!).
- **Salvage:** Use $M = 2^{12} = 4096$ (fits in a 16 KiB L1-resident decode LUT) with largest-remainder apportionment guaranteeing $f_s \ge 1$ for every active symbol.

## 2. Encoding in Forward Order Without LIFO Reversal
- **Failure Mode:** Because rANS is an asymmetric stack (LIFO: Last-In, First-Out), encoding `symbols[0..N-1]` forward causes the decoder to emit `symbols[N-1..0]` in reverse order.
- **Quantitative Impact:** Verified in `sim.py`: forward-order encoding yields **`12.51%`** positional match on `int4_llm_weights` (completely reversing the weight tensor!).
- **Salvage:** Always encode blocks in reverse (`symbols[::-1]`) so streaming decoders reconstruct forward in natural memory order (`0..N-1`).

## 3. Huffman Coding on Skewed Sparsity Masks & Sparse KV Caches
- **Failure Mode:** Every prefix-free binary code assigns at least `1` integer bit to every symbol, hitting a hard floor of `1.0000` bits/symbol regardless of how close $p_0 \to 1$.
- **Quantitative Impact:** Verified in `sim.py`: on `skewed_95pct_sparsity_mask` ($H = 0.2900$), Huffman spends **`1.0000` bits/sym** (`0%` compression, `+0.7100` bits overhead), whereas rANS achieves **`0.2906` bits/sym** (**3.44× smaller**). On `sparse_int4_kv_cache`, Huffman spends `1.4546` vs rANS `1.0650` (**1.37× smaller**).
- **Salvage:** Use rANS for fractional-bit entropy coding (proven in `rans_beats_huffman_skewed_overhead` in `proofs.lean`).

## 4. Zero-Frequency Active Symbol (`f_s = 0`)
- **Failure Mode:** Truncating rare symbols to `f_s = 0` during frequency quantization causes `x // f_s` to crash with `ZeroDivisionError` (verified in `test_zero_frequency_symbol_raises_division_error`).
- **Salvage:** Enforce strict floor `f_s >= 1` for every active symbol before apportioning remaining mass `M - n_active`.
