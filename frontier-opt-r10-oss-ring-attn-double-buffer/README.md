# Ring Attention with Double-Buffered Async KV Overlap & Online LSE Merging

**Lab:** `frontier-opt-r10-oss-ring-attn-double-buffer`

Partitions sequence length $S$ across $P$ ranks ($B = S/P$ tokens per rank) and circulates KV blocks around a logical ring while overlapping asynchronous `Send/Recv` with local FlashAttention block computation. Combining **exact associative online Log-Sum-Exp (LSE) merging** with **Striped token assignment** (`token t -> rank t % P`) achieves:
- Exact numerical equivalence (`< 1e-15` FP64 max error) to full $\mathcal{O}(S^2)$ causal and non-causal attention,
- **$P\times$ smaller** per-rank KV memory vs `AllGather-KV`,
- **100% communication hiding** whenever $T_{\text{comp}} \ge T_{\text{comm}}$ via double-buffered KV buffers,
- Near-perfect causal load balance (`1.003x–1.014x` vs Contiguous Ring's `1.749x–1.874x` straggler bottleneck).

---

## 1. Formal Verification (`proofs.lean`)

`proofs.lean` compiles cleanly in pure Lean 4 (`Init` only — zero `Mathlib`, zero `sorry`, zero custom `axiom`) with **13 formal theorems**:

| # | Theorem | Formal Guarantee |
|---|---------|------------------|
| 1 | `ringShard_lt` | Every ring step `(r + step) % P` addresses a valid shard `< P` |
| 2 | `ringShard_injective` | Distinct steps `< P` never revisit the same KV shard |
| 3 | `ringShard_surjective` | Every rank visits every shard `k < P` (with #2: exact bijection!) |
| 4 | `lse_max_assoc` | Associativity of LSE log-domain max tracker |
| 5 | `lse_max_comm` | Commutativity of LSE log-domain max tracker |
| 6 | `online_attn_merge_assoc` | Associativity of unnormalized `(num, den)` attention accumulation |
| 7 | `online_attn_merge_comm` | Commutativity of `(num, den)` merge (invariant to ring visit order) |
| 8 | `lse_rescale_ratio_invariant` | Scaling `(num, den)` by `s = exp(m_old - m_new)` preserves exact `num / den` |
| 9 | `double_buffer_beats_serialized` | `P * max(T_comp, T_comm) < P * (T_comp + T_comm)` for positive timings |
| 10 | `double_buffer_full_comm_hiding` | `T_comm ≤ T_comp => P * max(T_comp, T_comm) = P * T_comp` (0 exposed comm) |
| 11 | `kv_memory_sharding_reduction` | Per-rank KV memory `kv_shard < P * kv_shard` for `P ≥ 2` |
| 12 | `contiguous_causal_straggler_imbalance` | `2 * P^2 = 2 * sumOneTo P + P * (P - 1)` (~2x straggler waste on rank `P-1`) |
| 13 | `striped_vs_contiguous_imbalance_reduction` | Striped token imbalance `B * (P - 1)` is strictly `B`x smaller than contiguous `B^2 * (P - 1)` |

---

## 2. Empirical Benchmarks (`sim.py`, $d = 64$, $T_{\text{comp}} = 1.0, T_{\text{comm}} = 0.45$)

| Config ($P, S$) | Max Err (Causal Striped / Full) | Causal Imbalance (Contig $\to$ Striped) | Causal Wall Time (Contig $\to$ Striped) | Striped vs Contig Speedup | Double-Buffer Overlap Speedup | Comm Hidden | KV Mem Reduction |
|-----------------|---------------------------------|-----------------------------------------|-----------------------------------------|---------------------------|-------------------------------|-------------|------------------|
| $P=4, S=512$ | `8.88e-16` / `3.33e-16` | `1.749x -> 1.0058x` | `3.50 -> 2.02` | **1.74x** | **1.89x** | **100.0%** | **4x** |
| $P=8, S=512$ | `6.66e-16` / `3.89e-16` | `1.873x -> 1.0136x` | `7.51 -> 4.06` | **1.85x** | **1.89x** | **100.0%** | **8x** |
| $P=4, S=1024$ | `5.83e-16` / `5.00e-16` | `1.749x -> 1.0029x` | `3.50 -> 2.01` | **1.74x** | **1.90x** | **100.0%** | **4x** |
| $P=8, S=1024$ | `7.77e-16` / `3.05e-16` | `1.874x -> 1.0068x` | `7.50 -> 4.03` | **1.86x** | **1.89x** | **100.0%** | **8x** |

---

## 3. Reproduction

```bash
/home/spark/.elan/bin/lean proofs.lean
python3 sim.py
python3 verify.py
python3 -m pytest -q
```
