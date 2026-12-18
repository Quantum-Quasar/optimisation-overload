# Mathematical Proofs & Lean 4.36.0 Formalization (`verified-mlir-kernel-rewrites/`)

All 12 core correctness, memory-safety, hazard-freedom, and numerical-error theorems underlying `CertMLIR-RewriteEngine` and `HighamTreeCert` are machine-checked in pure **Lean 4.36.0 core** (`verified-mlir-kernel-rewrites/proofs.lean`, `Init` only, **0 Mathlib**, **0 `sorry`**, **0 custom axioms**).

Verify directly via:
```bash
/usr/bin/lean verified-mlir-kernel-rewrites/proofs.lean
```

## 1. Tile-Index Bijection & Boundary Memory Safety (Theorems 1–3)

- **Theorem 1 (`tile_index_bijection_and_bounds`):**
  For any tile width $B_M > 0$ and local lane index $l_m < B_M$, flattening $(t_m, l_m) \mapsto t_m \cdot B_M + l_m$ has exact left-inverse $\text{idx} \mapsto (\lfloor \text{idx}/B_M \rfloor, \text{idx} \bmod B_M)$ and is therefore injective.
- **Theorem 2 (`non_divisible_tile_oob_witness` — Dead End D2):**
  If $B_M > 0$ and $M \bmod B_M \ne 0$, then the ceiling-tiled extent satisfies
  $$\left\lceil \frac{M}{B_M} \right\rceil \cdot B_M = \left\lfloor \frac{M + B_M - 1}{B_M} \right\rfloor \cdot B_M > M.$$
  Hence any unmasked tile load/store on a non-divisible dimension strictly accesses out-of-bounds memory addresses $\ge M$.
- **Theorem 3 (`predicated_mask_inbounds_safety`):**
  Guarding every load/store with the predicate $t_m \cdot B_M + l_m < M$ guarantees strict in-bounds memory safety ($< M$) for all problem shapes regardless of $M \bmod B_M$.

## 2. L2 Cache CTA Swizzle Bijectivity (Theorem 4)

- **Theorem 4 (`l2_swizzle_bijection`):**
  For Triton's grouped CTA rasterization with group size $G > 0$ on a $\text{grid}_M \times \text{grid}_N$ launch grid:
  $$\text{gid} = \left\lfloor \frac{\text{pid}}{G \cdot \text{grid}_N} \right\rfloor, \quad \text{first}_M = \text{gid} \cdot G, \quad g_M = \min(\text{grid}_M - \text{first}_M, G),$$
  $$\text{pid}_M = \text{first}_M + (\text{rem} \bmod g_M), \quad \text{pid}_N = \left\lfloor \frac{\text{rem}}{g_M} \right\rfloor, \quad \text{rem} = \text{pid} \bmod (G \cdot \text{grid}_N).$$
  For every $\text{pid} < \text{grid}_M \cdot \text{grid}_N$:
  1. $\text{pid}_M < \text{grid}_M$ and $\text{pid}_N < \text{grid}_N$ (zero OOB tile coordinates);
  2. $\text{unswizzle}(\text{pid}_M, \text{pid}_N) = \text{pid}$ (exact left-inverse $\implies$ bijection on $\text{Fin}(\text{grid}_M \cdot \text{grid}_N)$: zero duplicate writes, zero skipped tiles).

## 3. Split-K Partition Completeness & Disjointness (Theorem 5)

- **Theorem 5 (`split_k_partition_completeness`):**
  For $K > 0$, $S > 0$, and $\text{chunk} = \lfloor (K + S - 1)/S \rfloor$:
  1. $\text{chunk} > 0$;
  2. Every $k < K$ maps to a unique split $s = \lfloor k / \text{chunk} \rfloor < S$ with $s \cdot \text{chunk} \le k < \min((s+1)\cdot\text{chunk}, K)$;
  3. Any two distinct splits $s_1 < s_2$ are strictly disjoint: $\min((s_1+1)\cdot\text{chunk}, K) \le s_2 \cdot \text{chunk}$.

## 4. TMA Async Ring-Buffer Hazard Freedom & SMEM Capacity (Theorems 6–7)

- **Theorem 6 (`ring_buffer_raw_war_hazard_freedom` — Dead End D3):**
  In a $P$-stage ($P \ge 2$) circular TMA ring buffer assigning iteration $t$ to slot $t \bmod P$:
  1. Iterations $t$ and $t + P$ alias the exact same SMEM slot: $(t + P) \bmod P = t \bmod P$.
  2. Enforcing `mbarrier.wait` ($\text{prod\_done}(t) \le \text{cons\_start}(t)$) and consumer-release `mbarrier.arrive` ($\text{cons\_done}(t) \le \text{prod\_start}(t+P)$) guarantees zero RAW overlap and zero WAR overlap on every reused slot.
  3. Omitting the consumer-release barrier ($\text{prod\_start}(t+P) < \text{cons\_done}(t)$) produces a strict WAR overlap ($\text{cons\_done}(t) - \text{prod\_start}(t+P) > 0$).
- **Theorem 7 (`ring_buffer_smem_capacity_sound`):**
  H100/B200 per-SM SMEM capacity is exactly $228 \times 1024 = 233{,}472$ bytes; any $P$-stage pipeline with $P \cdot \text{stage\_bytes} + \text{epilogue\_bytes} > 233{,}472$ is hardware-infeasible.

## 5. Higham Error Certificates & Online-Softmax Stability (Theorems 8–12)

- **Theorem 8 (`higham_gamma_monotone_in_depth`):**
  For unit roundoff $u = 1/U$ ($U = 2^p$), Higham's factor $\gamma_d(u) = \frac{d u}{1 - d u} = \frac{d}{U - d}$ is monotone in reduction depth: whenever $d_1 \le d_2 < U$, cross-multiplication gives $d_1(U - d_2) \le d_2(U - d_1)$.
- **Theorem 9 (`split_k_depth_reduction_tighter_bound`):**
  For $2 \le S$ and $S + 2 \le K$, split-K reduction depth satisfies
  $$d_{\text{split}} = \left\lceil \frac{K}{S} \right\rceil + (S - 1) < K.$$
  Combined with Theorem 8, FP32 split-K yields a strictly tighter worst-case Higham $\gamma$ bound than sequential $K$-step accumulation.
- **Theorem 10 (`bf16_higham_breakdown_at_256` — Dead End D1):**
  In BF16 ($U_{\text{BF16}} = 256$), any depth $d \ge 256$ violates Higham's $d \cdot u < 1$ validity condition ($\gamma_d$ diverges / swamping occurs), whereas FP32 ($U_{\text{FP32}} = 16{,}777{,}216 = 65{,}536 \times 256$) remains strictly valid for all $d \le 16{,}777{,}215$.
- **Theorem 11 (`compositional_two_tier_error_bound`):**
  Exact algebraic identity $(D + g_1)(D + g_2) = D^2 + (g_1 + g_2)D + g_1 g_2$, justifying `HighamTreeCert`'s compositional inner-MMA + epilogue error envelope:
  $$\Gamma_{\text{total}} = \gamma_{\text{local}}(u_{\text{acc}}) + \gamma_{\text{epilogue}}(u_{\text{partial}}) + \gamma_{\text{local}}(u_{\text{acc}})\,\gamma_{\text{epilogue}}(u_{\text{partial}}).$$
- **Theorem 12 (`online_softmax_shift_nonpositive_no_overflow` — Dead End D4):**
  Setting $m_{\text{new}} = \max(m_{\text{old}}, m_{\text{tile}})$ guarantees $m_{\text{old}} - m_{\text{new}} \le 0$ and $x - m_{\text{new}} \le 0$ for all tile logits $x \le m_{\text{tile}}$, ensuring every exponential argument is non-positive ($e^{\cdot} \le 1$, zero `exp` overflow).
