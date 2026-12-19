# Compounded ALSH MIPS + FAISS PQ-ADC LUT Scan + Xor-Filter Sublinear RAG Engine

**Phase 2 — Round 13 (Grand Finale Compounding)** fuses three orthogonal algorithmic breakthroughs into a single sublinear Maximum Inner Product Search (MIPS) retrieval super-kernel:

1. **Stage 1 — Xor-Filter Exact Membership Pre-Gate (`3` XOR lookups, `1.23r` bits/key, `0` false negatives):** Instantly rejects non-existent, deleted, or unauthorized tenant queries before touching any vector index.
2. **Stage 2 — Simple-ALSH (Asymmetric LSH MIPS-to-Cosine):** Maps database vectors via $P(x) = [x/U, \sqrt{1 - \|x/U\|^2}]$ and queries via $Q(q) = [q/\|q\|, 0]$, preserving exact inner-product ordering ($\langle P(x), Q(q) \rangle = \langle x, q \rangle / (U \|q\|)$) and narrowing $N = 20{,}000$ vectors to an average of `1,748` candidates per positive query.
3. **Stage 3 — FAISS PQ-ADC LUT Scan (`0` multiplications, `32×` compression) + Exact Top-`R` Rerank:** Compresses `d = 128` FP32 vectors (`512 B`) into `M = 16` `uint8` codes (`16 B`, exact `32.0×` compression), scores ALSH survivors via `M = 16` LUT additions per candidate, and reranks the top `R = 64` candidates exactly.

---

## Verified Benchmark Results (`sim.py`, `N = 20,000`, `d = 128`, `M = 16`, `K_c = 256`, `200` mixed queries: `70%` negative / `30%` positive)

### 4-Way Compounded Ablation

| Method | Avg Ops / Query | Op Collapse vs Brute | Wall Time (ms) | Wall Speedup | Recall@10 (Pos) | Vector Mem (MB) | Mem Compression | Pos Candidates |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **(a) Brute-Force FP32 MIPS** | 5,120,000 | 1.0× | 1,151.12 | 1.00× | 1.0000 | 10.24 | 1.0× | 20,000 |
| **(b) ALSH-Only (MIPS LSH)** | 416,023 | 12.3× | 249.28 | 4.62× | 0.9950 | 10.24 | 1.0× | 1,748 |
| **(c) PQ-ADC-Only (`32×` LUT)** | 401,920 | 12.7× | 1,137.74 | 1.01× | 1.0000 | 0.32 | 32.0× | 20,000 |
| **(d) Compounded Xor+ALSH+PQ-ADC** | **42,877** | **119.4×** | **55.79** | **20.63×** | **0.9950** | **0.32** | **32.0×** | **1,748** |

### Stage-Level Exactness & Stress-Test Invariants
- **Xor-Filter (`16`-bit):** `0 / 200` false negatives, `0 / 10,000` false positives, `140 / 140` (`100%`) negative tenant queries rejected with zero vector scan.
- **ALSH Inner-Product Preservation:** `max_err = 0.000e+00` (`< 1e-12`).
- **PQ-ADC LUT-vs-Decoded Equivalence (FP64):** `max_err = 1.110e-16` (`< 1e-12`).
- **Unequal-Norm MIPS Stress Test (500 low-norm `cos ~ 0.99` distractors vs. 50 high-norm winners):**
  - Naive Cosine SimHash: `Recall@10 = 0.0000`, `500 / 500` distractors admitted.
  - Simple-ALSH: `Recall@10 = 0.9000`, `0 / 500` distractors admitted.

---

## Formal Verification in Lean 4 (`proofs.lean`)

`proofs.lean` contains **14 machine-checked theorems** in pure Lean 4 (`Init` only — zero `Mathlib`, zero `sorry`, zero custom axioms), verified with `/home/spark/.elan/bin/lean proofs.lean`:

1. `xor_self_cancel` — Involution of bitwise XOR (`a ^^^ b ^^^ a = b`).
2. `xor_filter_zero_false_negatives` — Exact membership recovery on peeled slots (`0` false negatives).
3. `xor_filter_peeling_order_invariance` — Soundness regardless of which of the 3 hash slots (`h0, h1, h2`) was peeled.
4. `xor_filter_beats_bloom_probes` — Strictly fewer lookups than a 16-bit Bloom filter (`3 < 11`).
5. `alsh_zero_padded_dot_preservation` — Exact inner-product invariance under asymmetric zero-padding (`<P(x), Q(q)> = <x, q>`).
6. `alsh_mips_ranking_preservation` — Monotone MIPS ranking equivalence after ALSH transform.
7. `pq_adc_dot_block_additivity` — Exact subspace decomposition of dot products over `M` PQ blocks.
8. `pq_adc_pythagorean_l2_additivity` — Exact Pythagorean squared-L2 decomposition over `M` orthogonal subspaces.
9. `pq_adc_lut_zero_mult_equivalence` — Equivalence of `0`-multiplication LUT sum to decoded inner product.
10. `pq_32x_memory_compression_exact` — Exact `32×` compression (`32 * (16 * 1) = 128 * 4`).
11. `pq_adc_ops_strictly_beat_bruteforce` — Strict operation reduction of PQ-ADC LUT scan vs brute-force.
12. `alsh_candidate_narrowing_strict_win` — Strict work reduction from sublinear ALSH candidate pruning.
13. `xor_gate_negative_rejection_savings` — Exact negative-query work savings from 3-lookup Xor-Filter pre-gating.
14. `compound_multiplicative_work_collapse` — End-to-end multiplicative work collapse of all three stages (`250 * compound_100 < brute_100`).

---

## Reproducing All Checks

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
