# Formal Derivations & Proofs: `gqa-kv-head-replication-tp`

All 10 core arithmetic and crossover theorems are machine-checked in pure **Lean 4.36.0 core (`Init` only, zero `Mathlib`, zero `sorry`, zero custom axioms)** in `proofs.lean`.

## 1. Exact Subgroup Sequence-Sharded LSE Merge Identity
Let a KV head $g \in \{0, \dots, H_{kv}-1\}$ be shared by a TP subgroup of $R = P / H_{kv}$ ranks. Partition the $L$ KV tokens into $R$ disjoint slices $S_0, \dots, S_{R-1}$ of length $L/R$ (exact conservation `exact_seq_partition`: $R \cdot (L / R) + L \bmod R = L$).

For any query $q \in \mathbb{R}^d$, rank $r$ computes local statistics over $S_r$:
$$m_r = \max_{j \in S_r} \frac{q^\top k_j}{\sqrt{d}}, \quad \ell_r = \sum_{j \in S_r} e^{q^\top k_j / \sqrt{d} - m_r}, \quad o_r = \frac{1}{\ell_r} \sum_{j \in S_r} e^{q^\top k_j / \sqrt{d} - m_r} v_j.$$
With global maximum $m^* = \max_r m_r$, the `ReduceScatter` combines:
$$o = \frac{\sum_{r=0}^{R-1} \ell_r e^{m_r - m^*} o_r}{\sum_{r=0}^{R-1} \ell_r e^{m_r - m^*}}.$$
This is algebraically identical to full-sequence softmax attention (verified to `4.44e-16` FP64 max abs error in `simulator.py`).

## 2. Communication & Memory Complexity
- **Cluster KV Memory:** Replication (D1) uses $R \cdot M_{\text{base}}$, whereas Subgroup-SeqShard (Alg 1) uses exact $1 \cdot M_{\text{base}}$ (`seqshard_exact_R_mem_reduction`, `seqshard_strictly_less_mem`), scaling max batch size by $\ge R\times$ (`max_batch_scales_by_R`).
- **Communication Volume:** Full KV AllGather (D2) transmits $2 B L d$ elements per layer, whereas Alg 1 transmits $2 B G d$ elements ($Q$ AllGather + $O$ ReduceScatter, independent of $L$). Whenever $L > G$, Alg 1 transmits strictly less data (`comm_seqshard_lt_kv_allgather`); at $L = 131072, G = 8$, savings exceed $16000\times$ (`llama3_128k_comm_savings_gt_16000x`).
- **Closed-Form Latency Crossover:** Alg 1 saves $\frac{R-1}{R} \frac{2 B L d b}{\text{BW}_{\text{HBM}}}$ per layer while paying $2 \tau_{\text{lat}} + \frac{R-1}{R} \frac{C_{\text{comm}}}{\text{BW}_{\text{IC}}}$, defining $L_{\text{crit}}$ where Alg 2 switches from Replication to SeqShard (`adaptive_router_dominates`).

## 3. Machine-Checked Theorem Index (`proofs.lean`)
1. `rep_factor_exact`
2. `seqshard_exact_R_mem_reduction`
3. `seqshard_strictly_less_mem`
4. `exact_seq_partition`
5. `subgroup_q_head_coverage`
6. `comm_seqshard_lt_kv_allgather`
7. `llama3_128k_comm_savings_gt_16000x`
8. `max_batch_scales_by_R`
9. `hbm_read_reduction_exact`
10. `adaptive_router_dominates`
