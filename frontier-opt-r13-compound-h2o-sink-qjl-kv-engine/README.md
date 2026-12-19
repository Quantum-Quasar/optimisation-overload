# `frontier-opt-r13-compound-h2o-sink-qjl-kv-engine`: Compounded StreamingLLM Sink + H2O Heavy-Hitter + QJL 1-Bit KV Engine

Three orthogonal KV-cache optimizations fused into a single **`O(1)`-memory, infinite-context** attention engine:
1. **StreamingLLM Permanent Attention Sinks (`S_sink`) + Rolling Recent Window (`B_rec`)** in FP16 with bounded in-cache RoPE positions, eliminating softmax collapse and RoPE OOD drift.
2. **H2O Heavy-Hitter Oracle (`B_hh`)** retaining the top-`B_hh` highest-attention-mass tokens strictly inside `[S_sink, T - B_rec)` (guaranteed pairwise disjoint with Sink and Recent tiers -> zero duplicate storage).
3. **QJL (Quantized Johnson-Lindenstrauss) 1-Bit Unbiased Residual Projection** bit-packing retained Heavy-Hitter keys to `1 * d + 16` bits (`144` bits vs `2,048` bits FP16 at `d = 128`, `14.22×` per-key compression) with provably unbiased inner-product estimation $\mathbb{E}[\widehat{\langle q, k \rangle}] = \langle q, k \rangle$.

Total Key-cache memory is strictly `O(1)` for arbitrary context length $T \to \infty$:
$$M_{\text{total}} = (S_{\text{sink}} + B_{\text{rec}}) \cdot 16 d + B_{\text{hh}} \cdot (1 \cdot d + 16)$$

## Machine-Checked Lean 4 Theorem Inventory (`proofs.lean`, Pure `Init` Only)
15 theorems verified with `/home/spark/.elan/bin/lean proofs.lean` (0 `Mathlib`, 0 `sorry`, 0 custom `axiom`):
1. `total_mem_formula` — Exact bit-budget identity `(S_sink + B_rec) * 16 * d + B_hh * (1 * d + 16)`.
2. `total_mem_o1_independent_of_T` — Strict `O(1)` invariance across arbitrary sequence lengths `T1, T2`.
3. `qjl_key_strictly_smaller_fp16` — `d + 16 < 16 * d` for all `d >= 2`.
4. `qjl_128_compression_ratio` — `> 14×` per-key compression at `d = 128` (`14 * 144 < 2048`).
5. `compound_strictly_smaller_than_fp16_eviction` — Strict compounding gain over FP16 StreamingLLM+H2O for all `B_hh >= 1, d >= 2`.
6. `compound_beats_full_kv_ratio` — `> 56×` KV-key memory collapse at `T = 4096, d = 128, S_sink = 4, B_rec = 60, B_hh = 128`.
7. `tier_sink_hh_disjoint` — Sink and Heavy-Hitter tiers are disjoint.
8. `tier_hh_rec_disjoint` — Heavy-Hitter and Recent tiers are disjoint.
9. `tier_sink_rec_disjoint` — Sink and Recent tiers are disjoint whenever `S_sink + B_rec <= T`.
10. `three_tier_pairwise_disjoint` — Combined 3-tier pairwise disjointness (zero duplicate KV storage).
11. `rope_cache_pos_bounded` — Contiguous in-cache RoPE positions stay strictly within `[0, L_max)`.
12. `qjl_sign_odd_symmetry` — `signSym (-x) = -signSym x`.
13. `qjl_sign_scale_invariance` — `signSym (c * x) = signSym x` for all `c > 0`.
14. `qjl_antithetic_even_and_linear` — Evenness under `g -> -g` and strict linearity in the query `q1 + q2`.
15. `h2o_eviction_mass_bound` — Evicted tail mass `M_evict <= eps` bounds retained mass loss directly.

## Verified Ablation Table (`sim.py`, `T = 4096, d = 128, S_sink = 4, B_hh = 128, B_rec = 60`)
- **3-Tier Disjoint Partition**: Verified `True` (0 duplicate tokens across Sink, HH, Recent)
- **QJL 1-Bit Unbiasedness (4,000 trials)**: `mean_err = +0.00033` (`|err| < 0.02`, `48×` lower bias than naive 1-bit coordinate sign rounding `0.0158`)

| Method | Key RAM | Compression | Attention Cos Sim | Mean L2 Err | Max RoPE Pos |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full FP16 KV Cache** | `1,024.00 KB` | `1.00×` | `1.00000` | `0.00000` | `4095` (`O(T)`) |
| **Sliding-Window Only** | `16.00 KB` | `64.00×` | `0.23674` | `1.77560` | `63` |
| **StreamingLLM + H2O (FP16)** | `48.00 KB` | `21.33×` | `1.00000` | `0.00103` | `191` (`O(1)`) |
| **Compound Sink + H2O + QJL-1bit** | **`18.25 KB`** | **`56.11×`** | **`0.99945`** | **`0.04136`** | **`191`** (`O(1)`) |

## Reproduction
```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 -m pytest -q
python3 verify.py
```
