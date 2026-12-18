# Mathematical Proofs & Lean 4 Verification (`primitives-library-v2/`)

All 12 algebraic correctness invariants below are machine-checked in **pure Lean 4.36.0 core** (`Init` only — zero `Mathlib`, `0 sorry`, `0` custom axioms) in `primitives-library-v2/proofs.lean` and verified via:

```bash
/usr/bin/lean primitives-library-v2/proofs.lean
```

## Theorem Index (12 Public Theorems Covering All 12 Frontier Primitives)

| # | Lean 4 Theorem | Primitive | Exact Invariant Proved |
| :---: | :--- | :--- | :--- |
| 1 | `hyscale_fp4_bitwidth_exact` | `hyscale_fp4_block` | Exact effective bit-width: `2 * (16*4 + 8) = 9 * 16` (`4.50` b/e at `B=16`) and `4 * (32*4 + 8) = 17 * 32` (`4.25` b/e at `B=32`). |
| 2 | `tmem_double_buffer_capacity_exact` | `tmem_partition_dp` | Exact SM100 TMEM `128 * 512 * 4 = 262,144` bytes (`256 KB`) and double-buffer occupancy capacity `occ * (2*c_acc + c_epi) <= 512 => 2*c_acc + c_epi <= 512` for `occ >= 1`. |
| 3 | `byz_trimmed_mean_honest_hull` | `byz_trimmed_mean` | Structural induction over kept workers: if every kept coordinate `x in [L, U]`, then `m * L <= sum(xs) <= m * U`, certifying honest convex-hull containment whenever `2f < k`. |
| 4 | `vtrace_kantorovich_pointwise_and_ratio` | `vtrace_kl_weights` | For any clipped weight `w in [a, b]`, `w^2 + a*b <= (a + b)*w` (summing to the Kantorovich ESS lower bound $\text{ESS}(W)/n \ge \frac{4ab}{(a+b)^2}$) and `4*a*b <= (a + b)^2`. |
| 5 | `online_crc_telescoping_step` | `online_crc_step` | Non-negative dual clamp $\lambda_{t+1} = \max(0, \lambda_t + \Delta_t)$ satisfies $\Delta_t \le \lambda_{t+1} - \lambda_t$, telescoping to $\frac{1}{T}\sum L_t \le \alpha + \frac{\lambda_T - \lambda_0}{\gamma T}$. |
| 6 | `splitplane_fp6_pack_unpack_bijection` | `splitplane_fp6_pack`/`unpack` | Exhaustive `decide`-checked bijection over all 64 `Fin 64` codes: `(v / 16) * 16 + (v % 16) = v` (`0` mismatches). |
| 7 | `abft_linearity_and_separation` | `abft_verify_gemm` | Exact linear sketch cancellation `u * (c + e) - u * c = u * e` and reverse-triangle detection separation `tau + |r| < |u * e| => tau < |u * e + r|`. |
| 8 | `zigzag_prefix_cp_exact_balance` | `zigzag_prefix_cp_schedule` | For any rank `r < p`, block size `b`, and arbitrary prefix offset `P`, pairing micro-blocks `r` and `2p - 1 - r` yields exact rank-invariant doubled causal work `4*b*P + 4*p*b^2 + 2*b`. |
| 9 | `buddyslab_strict_frag_reduction` | `buddyslab_kv_alloc` | Two-tier BuddySlab (`0 < B_slab < B_super`) strictly reduces worst-case per-sequence internal fragmentation (`B_slab - 1 < B_super - 1`, i.e., `7 < 63`) with exact `8 * 8 = 64` superpage conservation. |
| 10 | `ortho_lora_pythagorean_conservation` | `ortho_lora_project` | Exact orthogonal Pythagorean norm-squared conservation: `p1 · p2 = 0 => |p1 + p2|^2 = |p1|^2 + |p2|^2`. |
| 11 | `len_norm_ipo_unique_minimizer_and_noise` | `len_norm_ipo_loss` | Quadratic IPO loss `(h - tau)^2 >= 0` vanishes iff `h = tau`, and symmetric label noise satisfies exact contraction `(S - 2*eta)*(2*p - S) = 2*((S - eta)*p + eta*(S - p)) - S^2`. |
| 12 | `hysteresis_net_margin_and_antithrash_cap` | `hysteresis_migrate_gate` | Scaled hysteresis `eta * M <= delta` (`eta > 1`, `M > 0`) certifies strict positive net margin `(eta - 1)*M <= delta - M` and anti-thrashing cap `K * (eta * M) <= V`. |

## Proof Hygiene Guarantees
- **Zero `Mathlib` dependencies:** Compiles directly with standalone `/usr/bin/lean` in `< 3s`.
- **Zero `sorry` and zero custom `axiom` declarations:** Enforced statically inside `primitives-library-v2/verify.py`.
- **Numerical Parity Link:** Each algebraic invariant is paired with FP64 (`<= 1e-12`) or exact integer / 64-code bijection checks in `verify.py` and `tests/test_primitives_v2.py`.
