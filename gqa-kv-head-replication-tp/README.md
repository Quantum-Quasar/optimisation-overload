# `gqa-kv-head-replication-tp`

**Wave 74 — GQA KV-Head Replication vs All-Gather Trade-Off When TP Degree Exceeds KV Heads**

## Problem Statement
Grouped-Query Attention (GQA) models use far fewer KV heads than query heads (e.g., Llama-3 70B has $H_q = 64, H_{kv} = 8$; Qwen-GQA4 has $H_{kv} = 4$). When serving at Tensor Parallelism degree $P > H_{kv}$ (e.g., $P = 16$ or $P = 32$), the replication factor $R = P / H_{kv} \ge 2$ forces a fundamental trade-off:
- **Naive KV Replication (D1)** duplicates every KV head $R\times$ across the cluster, slashing maximum batch size by $R\times$ and causing HBM OOM at long context.
- **Unoverlapped Full-KV AllGather (D2)** keeps $1\times$ KV memory but gathers $O(B \cdot L \cdot d)$ KV bytes across ranks every decode step, saturating interconnect bandwidth.

## Novel Algorithms
1. **`Subgroup-SeqShard-LSE-Merge-TP` (Alg 1):** Partitions the $P$ TP ranks into $H_{kv}$ subgroups of size $R = P / H_{kv}$. Within each subgroup, the shared KV head is sharded along sequence length ($L/R$ tokens per rank $\implies$ exact $1.0\times$ cluster KV memory and $R\times$ lower HBM read bandwidth per rank). Decode AllGathers only the tiny query vectors $Q$ ($O(B \cdot G \cdot d)$, completely independent of $L$), runs local attention on $L/R$ tokens, and merges outputs via exact log-sum-exp `ReduceScatter`.
2. **`Adaptive-Dual-Regime-KV-Router` (Alg 2):** Computes the closed-form crossover sequence length $L_{\text{crit}}$ where HBM read savings exceed subgroup collective latency. Uses Replication strictly when $L < L_{\text{crit}}$ and KV memory is under 80% HBM budget, and switches to `Subgroup-SeqShard-LSE-Merge-TP` otherwise.

## Headline Verified Results
- **Exact FP64 Parity:** `4.44e-16` max abs error (`< 1e-13` gate) between unsharded GQA and `Subgroup-SeqShard-LSE-Merge-TP`.
- **Llama3-70B TP16 Short 2K ($R=2, L_{\text{crit}}=13146$):** Alg2 routes to Replication (`200 us`), beating Alg1 (`743 us`) and D2 (`1366 us`).
- **Llama3-70B TP16 Long 32K ($R=2$):** Alg1/Alg2 cut latency to `3851 us` vs D1 (`6410 us`, `1.66x` faster) and D2 (`33797 us`, `8.78x` faster, `4033x` less comm) while halving KV memory (`10.74 GB` vs `21.47 GB`).
- **Llama3-70B TP32 Long 128K ($R=4$):** D1 OOMs (`85.90 GB > 40 GB` budget), D2 stalls at `354495 us` (`16132x` more comm), while Alg1/Alg2 run at `7070 us` using `21.47 GB` (`4.0x` memory reduction, `50.1x` faster than D2).
- **Lean 4.36.0 Proofs:** `10` theorems verified (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms).

## Reproduction
```bash
/usr/bin/lean gqa-kv-head-replication-tp/proofs.lean
python3 gqa-kv-head-replication-tp/verify.py
pytest -q gqa-kv-head-replication-tp/
```
