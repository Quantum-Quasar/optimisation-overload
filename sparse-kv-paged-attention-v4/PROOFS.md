# Formal Proofs & Derivations — `sparse-kv-paged-attention-v4`

Every core bound below is machine-checked in pure **Lean 4.36.0 core** (`Init` only, zero `Mathlib`, `0 sorry`, `0` custom axioms) in [`proofs.lean`](proofs.lean). Verify locally with:
```bash
/usr/bin/lean sparse-kv-paged-attention-v4/proofs.lean
```

---

## 1. Exact Internal Fragmentation Bound & Token Conservation (Theorems 1 & 2)

For a sequence of length $L \in \mathbb{N}$ stored in fixed-size KV pages of size $B_p \ge 1$, the number of allocated pages is $\lceil L / B_p \rceil = \lfloor (L + B_p - 1) / B_p \rfloor$, and the internal fragmentation waste in tokens is:
$$W(L, B_p) = \left\lceil \frac{L}{B_p} \right\rceil B_p - L.$$

**Theorem 1 (`fixed_page_internal_frag_bound`):** For all $L \in \mathbb{N}$ and $B_p > 0$:
$$0 \le W(L, B_p) \le B_p - 1 \quad \text{and} \quad L + W(L, B_p) = \left\lceil \frac{L}{B_p} \right\rceil B_p.$$

*Proof:* By Euclidean division of $L + B_p - 1$ by $B_p$:
$$B_p \cdot q + r = L + B_p - 1, \quad 0 \le r \le B_p - 1.$$
Hence $B_p \cdot q = L + (B_p - 1 - r)$, which immediately gives $L \le B_p \cdot q \le L + (B_p - 1)$, so $W(L, B_p) = B_p - 1 - r \le B_p - 1$ and $L + W(L, B_p) = B_p \cdot q$. $\square$

**Theorem 2 (`fixed_page_frag_ratio_bound`):** For any $L \ge L_{\min} > 0$ and $B_p > 0$, the relative internal fragmentation satisfies:
$$\frac{W(L, B_p)}{L} \le \frac{B_p - 1}{L} \le \frac{B_p - 1}{L_{\min}}$$
proved in exact cleared-denominator integer form $W(L, B_p) \cdot L_{\min} \le (B_p - 1) \cdot L$.

---

## 2. Two-Tier `BuddySlab(B_super, B_slab)` Fragmentation Reduction & Conservation (Theorems 3 & 4)

Under `BuddySlab-PagedKV(B_super, B_slab)` with $0 < B_{\text{slab}} < B_{\text{super}}$ and $B_{\text{slab}} \mid B_{\text{super}}$ (canonical choice: $B_{\text{super}} = 64$, $B_{\text{slab}} = 8$):
- The interior bulk is stored in $q = \lfloor L / B_{\text{super}} \rfloor$ superpages of size $B_{\text{super}}$.
- The remainder $r = L \bmod B_{\text{super}} \in \{0, \dots, B_{\text{super}} - 1\}$ is stored in $s = \lceil r / B_{\text{slab}} \rceil$ tail-slabs of size $B_{\text{slab}}$.

**Theorem 3 (`buddyslab_strict_frag_reduction` & `buddyslab_64_8_nine_x_witness`):**
$$B_{\text{slab}} - 1 < B_{\text{super}} - 1.$$
For $(64, 8)$, worst-case internal waste drops exactly **$9\times$** vs $B_p = 64$ ($63 = 9 \times 7$) and **$>36\times$** vs $B_p = 256$ ($255 > 36 \times 7$).

**Theorem 4 (`buddyslab_exact_token_conservation`):** For all $L \in \mathbb{N}$ and $B_{\text{super}}, B_{\text{slab}} > 0$:
$$L \le A_{\text{buddy}}(L), \quad W_{\text{buddy}}(L) \le B_{\text{slab}} - 1, \quad L + W_{\text{buddy}}(L) = A_{\text{buddy}}(L),$$
where $A_{\text{buddy}}(L) = q \cdot B_{\text{super}} + s \cdot B_{\text{slab}}$ and $W_{\text{buddy}}(L) = A_{\text{buddy}}(L) - L$.

---

## 3. AM-GM Closed-Form Optimal Page Size $B_p^*$ & Two-Tier Barrier Breaking (Theorems 5 & 6)

Consider the normalized per-token overhead of a single-tier fixed page size $B_p > 0$:
$$J(B_p) = \alpha B_p + \frac{\gamma}{B_p},$$
where:
- $\alpha = \frac{1 + \beta_{\text{prefix}}}{2\bar{L}}$ captures expected internal fragmentation plus radix prefix-alignment loss across branching factor $\beta_{\text{prefix}}$, and
- $\gamma = \frac{c_{\text{burst}} + c_{\text{pte}}}{s_{\text{tok}}}$ captures HBM3/HBM3e TMA burst-setup overhead plus page-table entry lookup cost in token-equivalents ($s_{\text{tok}} = 2 d_h b_e = 512\text{ B}$ per head K+V in BF16).

**Theorem 5 (`am_gm_page_size_optimality` & `am_gm_equality_at_optimum`):** For all $\alpha, \gamma, B_p \in \mathbb{N}$:
$$4 \alpha \gamma B_p^2 \le (\alpha B_p^2 + \gamma)^2,$$
equivalently $J(B_p) \ge 2\sqrt{\alpha \gamma}$, with equality iff $\alpha B_p^2 = \gamma$, yielding the unique continuous closed-form optimum:
$$B_p^* = \sqrt{\frac{\gamma}{\alpha}} = \sqrt{\frac{2\bar{L} \cdot (c_{\text{burst}} + c_{\text{pte}}) / s_{\text{tok}}}{1 + \beta_{\text{prefix}}}}.$$

Over power-of-two page sizes $2^k$, comparing $J(2^k) \le J(2^{k+1})$ yields $\alpha (2^{k+1} - 2^k) \ge \gamma (2^{-k} - 2^{-(k+1)}) \iff (B_p^*)^2 = \gamma/\alpha \le 2^k \cdot 2^{k+1}$, i.e., the **exact geometric-mean midpoint rule**.

**Theorem 6 (`buddyslab_beats_single_tier_am_gm` & `buddyslab_beats_am_gm_witness`):**
Because `BuddySlab(B_super, B_slab)` decouples fragmentation ($\propto B_{\text{slab}}$) from bulk burst/PTE amortization ($\propto 1/B_{\text{super}}$), its asymptotic cost $J_{\text{buddy}} = \alpha B_{\text{slab}} + \gamma / B_{\text{super}}$ strictly beats **every** single-tier page size $B_p > 0$ — including the continuous AM-GM optimum $B_p^*$ — whenever:
$$(\alpha B_{\text{slab}} B_{\text{super}} + \gamma)^2 < 4 \alpha \gamma B_{\text{super}}^2.$$
In Lean 4, `buddyslab_beats_am_gm_witness` certifies this for $(B_{\text{super}}=64, B_{\text{slab}}=8, \alpha=1, \gamma=1024)$: $1536^2 = 2{,}359{,}296 < 16{,}777{,}216 = 4 \cdot 1024 \cdot 64^2$.

---

## 4. Radix Prefix-Sharing Conservation Under Zero-Copy Sub-Slab Alignment (Theorem 7)

When $K$ sequences share a common prefix of length $P$ and radix sharing operates at alignment granularity $g$, each subsequent branch loses $P \bmod g$ unshared prefix tokens (total duplicated tokens $(K - 1)(P \bmod g)$).

**Theorem 7 (`radix_prefix_sharing_conservation`):** Whenever $g_1 \mid g_2$ (e.g., $g_1 = 8$ divides $g_2 = 64$ or $256$):
$$(K - 1)(P \bmod g_1) \le (K - 1)(P \bmod g_2).$$

*Proof:* Writing $g_2 = g_1 \cdot m$, `Nat.mod_mul_right_mod` gives $P \bmod g_1 = (P \bmod (g_1 m)) \bmod g_1 \le P \bmod (g_1 m) = P \bmod g_2$. Multiplying both sides by $(K - 1)$ preserves the inequality. $\square$

---

## 5. $O(1)$ Sub-Page Buddy Reclamation Eliminates Zombie-Page Waste (Theorem 8)

Consider a superpage partitioned into $M = B_{\text{super}} / B_{\text{slab}}$ slabs (for $(64,8)$, $M = 8$) where Quest/NSA sparse eviction keeps $k \in \{1, \dots, M-1\}$ slabs live and evicts $M - k$ slabs.

**Theorem 8 (`subpage_reclamation_eliminates_zombies`):** For $0 < k < M$ and $B_{\text{slab}} > 0$:
$$0 < k \cdot B_{\text{slab}}, \quad 0 < (M - k) \cdot B_{\text{slab}}, \quad k \cdot B_{\text{slab}} + (M - k) \cdot B_{\text{slab}} = M \cdot B_{\text{slab}}.$$
Because $k \cdot B_{\text{slab}} > 0$, a fixed-page allocator cannot free the superpage, leaving $(M - k) \cdot B_{\text{slab}} > 0$ zombie tokens pinned in HBM. `BuddySlab-PagedKV` clears the $M - k$ bits in its `uint8` liveness mask in $O(1)$ bitwise time, immediately returning all $(M - k) \cdot B_{\text{slab}}$ tokens to the slab free-list with **zero `memcpy`** and **zero zombie-slab waste**. $\square$
