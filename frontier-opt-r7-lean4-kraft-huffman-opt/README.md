# Lean 4 Formally Verified Kraft-McMillan Inequality & Huffman Optimality

A pure Lean 4 (`Init`-only) formalization of the **Kraft-McMillan Inequality**, **prefix-free unique decodability**, and **Huffman sibling-swap optimality**, paired with a Python Canonical Huffman + Larmore–Hirschberg Package-Merge length-limited codec benchmarked on quantized LLM weights, activations, and Zipfian token streams.

## Architecture
- `proofs.lean`: Pure Lean 4 (`Init` only — **0 `import Mathlib`, 0 `sorry`, 0 custom `axiom`**) defining `BTree`, `maxDepth`, `isFull`, `kraftSum`, `lookupSym`, `encode`, `decodeOne`, `decodeAll`, and `weightedPathLen` across **14 formally verified theorems**.
- `sim.py`: Canonical Huffman + Package-Merge length-limited (`<= L_max`) bit-level encoder/decoder verifying exact Kraft sums (`<= 1.0`), Shannon entropy bounds (`H(P) <= L < H(P) + 1`), lossless round-trip on 10,000-symbol streams, and graveyard diagnostics.
- `verify.py`: Standalone verification suite exiting `0`.
- `test_kraft_huffman.py`: 9 pytest unit & integration tests.
- `graveyard.md`: 3 rejected coding designs with exact quantitative failure modes.

## Lean 4 Theorem Inventory (14 Theorems — Pure `Init`)
| # | Theorem | Formal Guarantee |
|---|---------|------------------|
| 1 | `pow2_succ_eq_add` | `2^(k + 1) = 2^k + 2^k` |
| 2 | `kraftAt_le_pow2` | General Kraft-McMillan inequality for arbitrary binary prefix trees |
| 3 | `kraftAt_eq_pow2_full` | Exact Kraft equality (`kraftAt L d t = 2^(L - d)`) for full prefix trees |
| 4 | `kraftSum_le_pow2` | Root Kraft-McMillan inequality (`kraftSum L t <= 2^L`) |
| 5 | `decodeOne_lookupSym` | Single-symbol prefix-free decoding with arbitrary trailing suffix `rest` |
| 6 | `prefix_free_codes` | No valid codeword is a proper prefix of another (`c1 ++ rest = c2 -> s1 = s2 ∧ rest = []`) |
| 7 | `lookupSym_nonempty_node` | Every codeword in a non-trivial prefix tree has length `>= 1` |
| 8 | `decodeAll_encode_roundtrip` | Exact lossless round-trip `decodeAll t msg.length bits = some msg` for all messages |
| 9 | `huffman_exchange_strict` | Huffman swap optimality: `w2 < w1 ∧ d2 < d1 -> w1*d2 + w2*d1 < w1*d1 + w2*d2` |
| 10 | `huffman_exchange_le` | Weak Huffman exchange monotonicity (`w2 <= w1 ∧ d2 <= d1`) |
| 11 | `huffman_tree_swap_improves` | Full weighted path length strictly decreases under sibling/leaf swap |
| 12 | `huffman_merge_cost_identity` | Exact Huffman greedy merge recurrence `w1*(d+1) + w2*(d+1) = (w1+w2)*d + (w1+w2)` |
| 13 | `kraft_concrete_skewed_tree` | Concrete full Huffman tree satisfies `kraftSum 3 = 8 = 2^3` |
| 14 | `huffman_beats_fixed_4sym` | Skewed `[50, 25, 15, 10]` Huffman WPL `175 < 200` (fixed 2-bit code) |

## Verified Codec Benchmarks (`sim.py`, 10,000-symbol streams)
| Distribution | Fixed bpp | Shannon $H(P)$ | Huffman bpp (`Lmax`) | Package-Merge bpp (`Lmax`) | Bit Cut vs Fixed | Kraft Sum | Lossless |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `int4_gaussian_weights` (16 syms) | 4.00 | 2.533 | **2.568** (`9`) | **2.632** (`6`) | **35.80%** | `1.000` | `True` |
| `int8_laplace_acts` (256 syms) | 8.00 | 5.038 | **5.064** (`13`) | **5.083** (`10`) | **36.70%** | `1.000` | `True` |
| `zipf_512_tokens` (512 syms) | 9.00 | 4.834 | **4.868** (`13`) | **4.914** (`11`) | **45.91%** | `1.000` | `True` |

## Reproduction Commands
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
