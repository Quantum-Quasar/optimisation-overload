# Fenwick (Binary Indexed) Tree `O(log V)` Dynamic Weighted Sampling & Online Logit Updates

Fundamental data-structure & algorithmic optimization for dynamic LLM decoding (repetition penalties, grammar/FSM token bans, dynamic frequency weighting): replacing `O(V)` full-CDF reconstruction with a fixed-point integer **Fenwick Tree** supporting `O(log V)` point weight updates and **`O(log V)` binary-lifting inverse-CDF (`lower_bound`) sampling** — achieving bit-exact token-for-token equivalence to naive `O(V)` CDF sampling with **0 drift** and **715×–4,769× fewer operations** (**30×–99× wall-clock speedup**).

## Files
- `proofs.lean` — Pure Lean 4 (`Init` only; zero `Mathlib`, zero `sorry`, zero custom `axiom`) formalizing **15 theorems**: dyadic `lowbit` bounds, strict descent `n - lowbit n < n`, divisibility `n % lowbit n = 0`, concrete two's-complement bit isolation `i &&& (2^16 - i) = lowbit i`, prefix-sum monotonicity, exact Fenwick reconstruction `fenwickQuery a i = prefixSum a i`, exact step identity `fenwickSteps n = popcount n ≤ bitLen n = floor(log2 n) + 1`, binary-lifting invariant & unique-smallest-index `lower_bound` soundness, `4,096×` op collapse at `V = 65536`, and `16×` binary-lifting dominance over `O(log^2 V)`.
- `sim.py` — Deterministic Python/NumPy implementation of `NaiveCDFSampler` (`O(V)`), `FenwickFixedPointSampler` (`O(log V)` update + `O(log V)` binary lifting with exact integer scaling), and graveyard baselines (`NaiveLog2SqFenwickSampler`, `FloatFenwickSampler`).
- `verify.py` — Standalone verification script checking Lean 4 proofs, bit-exact equivalence (`0` mismatches, `0` banned tokens sampled, `0` drift), op/wall speedups across `V = 16384, 65536, 131072`, and all 3 graveyard probes.
- `test_fenwick_sample.py` — 9-test pytest suite.
- `graveyard.md` — 3 rejected designs with exact measured failure modes.

## Verified Results (`Q = 2,000` interleaved penalty updates, FSM bans & inverse-CDF samples)

| Vocab Size `V` | Naive `O(V)` Ops | Fenwick `O(log V)` Ops | Op Reduction | Naive Wall | Fenwick Wall | Wall Speedup | Mismatches / Drift |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16,384 | 32,770,000 | 45,852 | **714.7×** | 159.1 ms | 5.32 ms | **29.9×** | **0 / 0** |
| 65,536 | 131,074,000 | 51,849 | **2,528.0×** | 323.9 ms | 7.52 ms | **43.1×** | **0 / 0** |
| 131,072 | 262,146,000 | 54,973 | **4,768.6×** | 832.9 ms | 8.43 ms | **98.8×** | **0 / 0** |

## Reproducing
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 verify.py
python3 -m pytest -q
```
