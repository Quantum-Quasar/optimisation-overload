# Mathematical Proofs: Linear-Memory Chunked Fused LogSumExp + Cross-Entropy

## 1. Exactness of Online Chunked LogSumExp
Partition the vocabulary $V$ into disjoint chunks $C_1, \dots, C_K$ of size $C_V$. For a token row $h_i \in \mathbb{R}^D$ and chunk logits $z_{i,k} = h_i W_{C_k}^\top$, maintain running maximum $m_k$ and shifted partition sum $\ell_k$:
$$m_k = \max(m_{k-1}, \max_{v \in C_k} z_{i,v}), \qquad \ell_k = \ell_{k-1} e^{m_{k-1} - m_k} + \sum_{v \in C_k} e^{z_{i,v} - m_k}.$$
By induction on $k$, $\ell_k e^{m_k} = \sum_{j=1}^k \sum_{v \in C_j} e^{z_{i,v}}$, so $\operatorname{LSE}(z_i) = m_K + \log \ell_K$ is mathematically identical to full-materialized LogSumExp while avoiding overflow for arbitrary $\pm 12\sigma$ outliers.

## 2. Exact Chunked Backward via Logit Rematerialization
Given the cached scalar $\operatorname{LSE}(z_i)$ (only $4N$ bytes in HBM), Pass 2 recomputes $z_{i,k} = h_i W_{C_k}^\top$ inside SRAM/L2, forms $p_{i,k} = \exp(z_{i,k} - \operatorname{LSE}(z_i))$ and $dz_{i,k} = \frac{1}{N}(p_{i,k} - \mathbf{1}_{v=y_i})$, and accumulates:
$$dH_i = \sum_{k=1}^K dz_{i,k} W_{C_k}, \qquad dW_{C_k} = \sum_{\text{tiles } t} dz_{t,k}^\top H_t.$$
Peak logit workspace drops from $8NV$ bytes to $4 C_T C_V + 4N$ bytes ($> 4000\times$ reduction at $N=32768, V=262144$).

## 3. Machine-Checked Lean 4.36.0 Core Theorems (`proofs.lean`)
All 10 theorems are verified with `/usr/bin/lean fused-cross-entropy-chunked-vocab/proofs.lean` (`Init` only, 0 `sorry`, 0 custom axioms), certifying:
- `naive_fp32_oom_at_256k` & `chunked_ce_under_17mb_at_256k` (`> 4000x` peak memory reduction).
- `chunked_lse_traffic_independent_of_v` & `naive_traffic_monotone_in_v`.
- `gradient_conservation_exact` & `online_max_assoc`.
- `bf16_materialization_oom_at_64k_256k` & `atomic_dw_amplification_strict`.
- `double_buffered_under_34mb_at_512k`.
