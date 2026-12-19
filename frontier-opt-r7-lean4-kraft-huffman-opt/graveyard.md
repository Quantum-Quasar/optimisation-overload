# Graveyard: Rejected & Unsound Prefix-Coding Designs

This file documents three naive entropy-coding approaches that fail either Kraft-McMillan prefix-freeness or compression efficiency, with exact quantitative failure modes.

## 1. `[NOT PROMISING]` Non-Prefix Variable-Length Codes (`{0: '0', 1: '1', 2: '01'}`)
- **Idea:** Assign shorter codewords greedily without enforcing the prefix-free tree constraint (Kraft-McMillan inequality $\sum 2^{-l_i} \le 1$).
- **Exact Failure Mode:** Kraft sum reaches **`1.25 > 1.0`** (`non_prefix_kraft_sum = 1.25`), producing immediate decoding ambiguity (`encode([0, 1]) == "01" == encode([2])`, `non_prefix_ambiguous_collision = True`) and breaking unique decodability (Lean Theorems 4 & 6).
- **Breaks At:** Any code assignment with $\sum_i 2^{-l_i} > 1$.

## 2. `[NOT PROMISING]` Naive Length-Clamping of Huffman Codes (`min(l_i, L_max)`)
- **Idea:** To fit Huffman codes into a fixed-width hardware/GPU lookup table (e.g., `L_max = 5` bits for 16-symbol INT4 weights), simply clamp any Huffman length $> L_{\max}$ down to $L_{\max}$ instead of running Package-Merge.
- **Exact Failure Mode:** Clamping tail lengths increases $\sum 2^{-l_i}$ strictly above `1.0` — on the INT4 Gaussian weight distribution, clamping to `L_max = 5` inflates the Kraft sum to **`1.125 > 1.0`** (`naive_clamped_lmax5_kraft_sum = 1.125`), making it mathematically impossible to build any valid binary prefix tree!
- **Breaks At:** Whenever unconstrained Huffman has `max(l_i) > L_max` and lengths are clamped without lengthening higher-frequency codewords via Larmore–Hirschberg Package-Merge.

## 3. `[NOT PROMISING]` Fixed-Length Coding on Skewed Quantized ML Weights
- **Idea:** Store INT4 Gaussian weights, INT8 Laplace activations, or Zipfian token IDs in uniform fixed-width bitfields (`4`, `8`, `9` bits) to avoid entropy coding.
- **Exact Failure Mode:** Uniform INT4 coding wastes **`55.8%`** extra bandwidth over Canonical Huffman (`fixed_over_huff_int4_ratio_x = 1.5578x`, `4.00` bpp vs `2.568` bpp), and Zipfian 512-token streams waste **`45.91%`** of bits (`9.00` bpp vs `4.868` bpp). Package-Merge length-limited coding captures nearly all of the gain (`2.632` bpp at `L_max = 6` for INT4, `4.914` bpp at `L_max = 11` for Zipf) while bounding LUT width.
