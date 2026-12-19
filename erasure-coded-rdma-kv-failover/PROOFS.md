# Formal Proofs: `erasure-coded-rdma-kv-failover/`

All 11 theorems below are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms) in `erasure-coded-rdma-kv-failover/proofs.lean`, verified via:

```bash
/usr/bin/lean erasure-coded-rdma-kv-failover/proofs.lean
```

---

## 1. MDS Reed-Solomon Storage, Write Bandwidth & Erasure Thresholds

### Theorem 1 (`rs_mds_storage_overhead_beats_replication`)
For any $k \ge 2$ data shards, $m \ge 1$ parity shards, and shard size $S > 0$, MDS Reed-Solomon storage $(k + m) S$ strictly beats $(m + 1)$-way full replication $(m + 1) k S$:
$$(m + 1) k S - (k + m) S = m(k - 1) S > 0.$$
By **Corollary 11** (`concrete_rs82_vs_3x_replication_domination`), RS$(8, 2)$ uses $10$ shards vs $24$ shards for 3x replication (saving $14$ shards per stripe, a **$2.40\times$ storage reduction**).

### Theorem 2 (`rs_parity_write_bandwidth_beats_replication` — F2 Certificate)
RS$(k, m)$ writes $m S$ parity bytes vs $m k S$ extra replica bytes under $(m + 1)$-way replication, saving $m(k - 1) S > 0$ bytes — an exact **$k$-fold RDMA write bandwidth reduction** ($8.0\times$ for RS$(8, 2)$).

### Theorem 3 (`rs_mds_erasure_recovery_sufficiency`) & Theorem 4 (`rs_mds_erasure_limit_barrier`)
Out of $n = k + m$ total shards, any $f \le m$ simultaneous failures leave $(k + m) - f \ge k$ surviving shards (exact recovery guaranteed because every $k \times k$ submatrix of a Systematic Cauchy generator matrix over $\text{GF}(2^8)$ is nonsingular for $k + m \le 256$). Conversely, if $f > m$, then $(k + m) - f < k$, establishing the exact information-theoretic `breaks_at` boundary.

### Theorem 9 (`gf256_xor_involution_exactness`)
In characteristic 2, $(a \oplus b) \oplus b = a$, certifying exact algebraic cancellation for $\text{GF}(2^8)$ additive parity recovery.

---

## 2. Sub-Millisecond RDMA Pipelining & Anti-Recomputation-Storm Guarantees

### Theorem 5 (`layerwise_rdma_parity_hiding`)
Pipelining asynchronous one-sided RDMA parity writes behind layer compute across $L \ge 2$ layers hides all $L - 1$ intermediate layers, exposing only $t_{\text{rdma}}$ vs unpipelined $L \cdot t_{\text{rdma}}$ and saving $(L - 1) t_{\text{rdma}} > 0$.

### Theorem 6 (`layerwise_failover_resume_dominates_stop_the_world` — F3 Certificate)
Streaming layer-0 KV reconstruction to resume decoding immediately exposes $t_0$ vs stop-the-world full-context rebuild $L \cdot t_0$, strictly saving $(L - 1) t_0 > 0$ (an exact $L$-fold time-to-resume speedup).

### Theorem 7 (`parallel_scatter_gather_beats_serial_fetch`)
Issuing parallel one-sided RDMA READs to $k \ge 2$ surviving shards incurs $1 \cdot t_{\text{rtt}}$ vs $k \cdot t_{\text{rtt}}$ for serial fetching, strictly saving $(k - 1) t_{\text{rtt}} > 0$.

### Theorem 8 (`recomputation_storm_queue_amplification` — F1 Certificate) & Theorem 10 (`failover_zero_recompute_prefill_preservation`)
When a decode node hosting $S \ge 2$ active sessions fails, stateless recomputation serializes $S \cdot T_{\text{prefill}}$ work on the prefill pool and wastes $S \cdot L_{\text{ctx}} > 0$ prefill tokens, whereas RS-RDMA failover recomputes strictly **$0$ tokens** and strictly beats recomputation whenever $T_{\text{rdma}} < T_{\text{prefill}}$.
