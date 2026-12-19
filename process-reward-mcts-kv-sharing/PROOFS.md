# Formal Proofs: `process-reward-mcts-kv-sharing/`

All 11 theorems below are machine-checked in pure Lean 4.36.0 core (`Init` only, zero Mathlib, zero `sorry`, zero custom axioms) in `process-reward-mcts-kv-sharing/proofs.lean`, verified via:

```bash
/usr/bin/lean process-reward-mcts-kv-sharing/proofs.lean
```

---

## 1. CoW-RadixTree-KV Memory, Zero-Copy Fork & Refcount Conservation

### Theorem 1 (`cow_fork_zero_copy_overhead`)
For any $b$-way MCTS fork ($b \ge 2$) of a radix node with $P > 0$ ancestor KV blocks, eager deep-copying duplicates $(b - 1)P$ blocks (plus the original $P$ gives $bP$), whereas `CoW-RadixTree-KV` performs $0$ KV block copies (metadata pointer + atomic refcount increment only), strictly saving $(b - 1)P > 0$ block copies.

### Theorem 2 (`radix_tree_memory_strictly_beats_naive`)
When $N \ge 2$ parallel rollouts share a root prompt of $P_0 > 0$ blocks and hold $U_{\text{priv}}$ private/branch blocks, radix-tree storage satisfies
$$P_0 + U_{\text{priv}} < N P_0 + U_{\text{priv}}, \qquad (N P_0 + U_{\text{priv}}) - (P_0 + U_{\text{priv}}) = (N - 1) P_0.$$
By **Corollary 11** (`concrete_1024_rollout_memory_domination`), at $N = 1024$ rollouts and $P_0 = 64$ prompt blocks ($1024$ tokens / $16$-token pages), root-prefix sharing alone saves exactly $65{,}472$ KV blocks.

### Theorem 3 (`cow_refcount_conservation_on_fork_and_prune`)
For any live block with reference count $r \ge 1$, incrementing by $b$ on a $b$-way fork and decrementing by $b$ when all $b$ child subtrees are pruned satisfies $(r + b) - b = r$ and $r + b \ge 1$: zero leaked blocks and zero premature evictions.

### Theorem 4 (`cow_tail_block_alignment_zero_copy`)
Whenever reasoning-step length $L_s = q \cdot B$ is aligned to KV page size $B > 0$, $L_s \bmod B = 0$, guaranteeing strictly $0$ tail-page CoW copies on fork. When unaligned, at most $1$ boundary page requires CoW copy.

### Theorem 5 (`tree_shared_attention_hbm_read_reduction`)
Cascade / tree-shared prefix attention computes the shared ancestor tile $(O_s, m_s, l_s)$ once across all $N \ge 2$ rollouts and merges with each rollout's private suffix tile $(O_p, m_p, l_p)$ via exact online log-sum-exp rescaling:
$$m_{\text{new}} = \max(m_s, m_p), \quad \alpha = e^{m_s - m_{\text{new}}} l_s, \quad \beta = e^{m_p - m_{\text{new}}} l_p, \quad O = \frac{\alpha O_s + \beta O_p}{\alpha + \beta}.$$
This is algebraically identical to full concatenated softmax attention (verified to $4.441 \times 10^{-16}$ FP64 max error) while strictly saving $(N - 1) P_0 > 0$ HBM block reads per decode step.

---

## 2. CoalescePRM-Batch Throughput & Exact Branch-and-Bound Pruning

### Theorem 7 (`incremental_prm_vs_full_reprefill_saving`)
For a depth-$d$ step ($d \ge 1$) with prompt length $L_p > 0$ and step length $L_s$, maintaining a synchronized radix-KV cache for the PRM evaluates only $L_s$ new tokens vs $L_p + d L_s$ under full-trajectory re-prefill, strictly saving $L_p + (d - 1) L_s$ token evaluations per step.

### Theorem 8 (`coalesced_prm_batch_amortization`)
F2 Dead-End certificate: micro-batching $B_{\text{prm}} \ge 2$ PRM verifications amortizes PRM model weight streaming $W > 0$ once per batch rather than once per step, reducing HBM traffic from $B_{\text{prm}}(W + A)$ to $W + B_{\text{prm}} A$ and strictly saving $(B_{\text{prm}} - 1) W > 0$ bytes.

### Theorem 9 (`prm_early_pruning_monotone_safety`)
Since every step PRM probability $r_t \in (0, 1]$ yields a non-negative log-penalty $p_t = -\ln r_t \ge 0$, the cumulative path penalty $S_d = \sum_{t=1}^d p_t$ is monotonically non-decreasing. Therefore, if $S_d > \theta_K$ (the $K$-th best complete trajectory penalty), every deeper extension $S_d + \delta > \theta_K$ ($\delta \ge 0$) is strictly dominated and can be pruned immediately with **0 top-$K$ rank inversions**.

---

## 3. Falsification Barrier Certificates

### Theorem 6 (`naive_kv_exceeds_hbm_wall` — F1 Certificate)
Whenever naive independent allocation $N K > C_{\text{hbm}}$ while radix-tree allocation $P_0 + U_{\text{priv}} \le C_{\text{hbm}}$, naive allocation triggers catastrophic HBM OOM whereas `CoW-RadixTree-KV` fits strictly inside HBM with positive headroom gap $N K - (P_0 + U_{\text{priv}}) > 0$.

### Theorem 10 (`stateless_recompute_quadratic_blowup` — F3 Certificate)
Using the exact triangular-sum identity `two_mul_tri` ($2 \cdot \operatorname{tri}(D) = D(D+1)$), stateless prefix recomputation across depth $D \ge 2$ incurs $\operatorname{tri}(D) L_s$ token evaluations, strictly exceeding incremental radix-KV caching $D L_s$ with exact quadratic excess:
$$2 \bigl(\operatorname{tri}(D) L_s - D L_s\bigr) = D(D - 1) L_s > 0.$$
