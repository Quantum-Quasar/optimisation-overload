# Formal Proofs for Core Reusable Primitives (`primitives-library-audit`)

Every algebraic theorem below is machine-checked in pure **Lean 4.36.0 core** (`primitives-library-audit/proofs.lean`, `0 sorry`, `0 custom axioms`, zero `Mathlib`) and paired with exact FP64 (`<= 1e-12`) / integer parity gates in `core_primitives.py` and `verify.py`.

## Theorem 1 — $2\times 2$ Walsh-Hadamard Involution & Parseval Conservation
**Lean 4:** `hadamard_2x2_involution`, `hadamard_2x2_parseval`

For any $(x_0, x_1) \in \mathbb{Z}^2$, define $H_2(x_0, x_1) = (x_0 + x_1, x_0 - x_1)$. Then:
1. $H_2(H_2(x_0, x_1)) = (2x_0, 2x_1)$, i.e., $H_2^2 = 2I_2$.
2. $(x_0 + x_1)^2 + (x_0 - x_1)^2 = 2(x_0^2 + x_1^2)$.

By Kronecker induction $H_{2^k} = H_2^{\otimes k}$, the normalized transform $\tilde{H}_B = B^{-1/2} H_B$ satisfies $\tilde{H}_B^\top = \tilde{H}_B$, $\tilde{H}_B^2 = I_B$, and $\|\tilde{H}_B x\|_2 = \|x\|_2$ (`fwht_block`: empirical max error `1.33e-15` involution, `4.26e-14` Parseval).

## Theorem 2 — Exact AM-GM Optimality of `OptBucket-FSDP`
**Lean 4:** `opt_bucket_amgm_lower_bound`

For the communication branch of the 2-stage FSDP/ZeRO-3 flow-shop makespan,
$$T_{\text{comm}}(B) = \beta M + \frac{T_{\text{bwd}}}{M} B + \frac{M \alpha}{B},$$
setting $a = T_{\text{bwd}} B^2$ and $b = M^2 \alpha$ yields $(a - b)^2 \ge 0 \implies 4ab \le (a+b)^2$, hence
$$\frac{T_{\text{bwd}}}{M} B + \frac{M \alpha}{B} \ge 2\sqrt{\alpha T_{\text{bwd}}},$$
with equality iff $B = B_{\text{AM-GM}} = M \sqrt{\alpha / T_{\text{bwd}}}$. Taking the minimum over $\{ \min(B_{\text{AM-GM}}, B_{\max}), B_{\text{cross}} \}$ yields the global minimizer of $T_{\text{pipe}}(B) = \max(T_{\text{comp}}(B), T_{\text{comm}}(B))$ on $(0, B_{\max}]$.

## Theorem 3 — Exact `AdaStage` Zero-Stall Ring-Buffer Bound
**Lean 4:** `adastage_zero_stall_ring_bound`

For positive $T_{\text{TMA}}, T_{\text{WGMMA}} \in \mathbb{N}^+$, define $S^* = \lceil T_{\text{TMA}} / T_{\text{WGMMA}} \rceil + 1 = \lfloor (T_{\text{TMA}} + T_{\text{WGMMA}} - 1) / T_{\text{WGMMA}} \rfloor + 1$. Then:
- **Sufficiency (zero stall):** $T_{\text{TMA}} \le (S^* - 1) T_{\text{WGMMA}}$, so steady-state initiation interval $\text{II}(S^*) = \max(T_{\text{WGMMA}}, T_{\text{TMA}} / (S^* - 1)) = T_{\text{WGMMA}}$.
- **Strict minimality:** $(S^* - 2) T_{\text{WGMMA}} < T_{\text{TMA}}$, so any smaller stage count $S < S^*$ strictly stalls the tensor-core pipeline.

## Theorem 4 — Exact `TierGate-KV` Breakeven & Conservative Sufficiency
**Lean 4:** `tiergate_kv_breakeven_exact_iff`, `tiergate_kv_conservative_sufficient`

In integer-scaled probability arithmetic ($0 \le p \le S$, $S > 0$):
1. Whenever $T_{\text{read}} \le T_{\text{recompute}}$, expected caching cost never exceeds recomputation savings iff $S \cdot T_{\text{write}} \le p \cdot (T_{\text{recompute}} - T_{\text{read}})$, i.e., $p \ge p^*_{\text{exact}} = T_{\text{write}} / (T_{\text{recompute}} - T_{\text{read}})$.
2. Meeting the conservative amortization threshold $S \cdot (T_{\text{write}} + T_{\text{read}}) \le p \cdot T_{\text{recompute}}$ implies $S \cdot T_{\text{write}} + p \cdot T_{\text{read}} \le p \cdot T_{\text{recompute}}$ (guaranteed non-negative net savings without division by $T_{\text{recompute}} - T_{\text{read}}$).

## Theorem 5 — Exact 2:4 FP16 + Metadata Compression Ratio
**Lean 4:** `sparse_24_metadata_compression_ratio`

For $g$ 4-element groups in FP16 ($4g$ weights = $64g$ bits dense), 2:4 structured storage keeps 2 FP16 values ($32g$ bits) plus two 2-bit indices per group ($4g$ bits) = $36g$ bits total, satisfying $16 \cdot (32g + 4g) = 9 \cdot (64g)$ — an exact $9/16 = 56.25\%$ memory footprint ($43.75\%$ reduction).

## Theorem 6 — Sinkhorn Dual-Potential Order Invariance
**Lean 4:** `sinkhorn_dual_bias_order_invariance`

For any token $t$ with row log-dual $u_t$ and any experts $e_1, e_2$, $s_{e_1} \le s_{e_2} \iff u_t + s_{e_1} \le u_t + s_{e_2}$. Since $\log P_{te} = u_t + (S_{te} + \varepsilon v_e) / \varepsilon$ and $\varepsilon > 0$, $\operatorname{TopK}_e(\log P_{te}) = \operatorname{TopK}_e(S_{te} + \varepsilon v_e)$ identically (`0` mismatches down to $\varepsilon = 10^{-4}$).

## Theorem 7 — KKT vs. Equal-Split Cauchy-Schwarz Savings Identity
**Lean 4:** `kkt_equal_split_dominance`

For two stages with $C_i(\epsilon_i) = c_{i,0} + a_i / \epsilon_i$ and $r_i = \sqrt{a_i}$, optimal KKT allocation $\epsilon_i^* = \epsilon_{\text{total}} r_i / (r_1 + r_2)$ yields variable cost $(r_1 + r_2)^2 / \epsilon_{\text{total}}$ while equal splitting yields $2(r_1^2 + r_2^2) / \epsilon_{\text{total}}$. The exact gap satisfies
$$2(r_1^2 + r_2^2) - (r_1 + r_2)^2 = (r_1 - r_2)^2 \ge 0,$$
proving strict dominance whenever $a_1 \ne a_2$.
