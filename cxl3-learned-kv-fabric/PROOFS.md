# Mathematical Proofs & Stability Analysis (`cxl3-learned-kv-fabric/`)

All 9 core theorems below are machine-checked in pure **Lean 4.36.0 core (`Init` only, zero `Mathlib`, `0 sorry`, `0` custom axioms)** in `cxl3-learned-kv-fabric/proofs.lean` (`lean cxl3-learned-kv-fabric/proofs.lean`).

---

## 1. Prefetch Bandwidth Stability & Demand-Spike Auto-Throttling

Let $B > 0$ be the effective CXL 3.1 port bandwidth, $\lambda_d \ge 0$ the demand fetch bandwidth, $\lambda_p \ge 0$ the asynchronous prefetch bandwidth, and $\rho_{\max} / S < 1$ (in scaled integer arithmetic with $S > 0$, $\rho_{\max} < S$) the target utilization ceiling.

**Theorem 1 (`prefetch_bandwidth_stability`):**
If $\lambda_d + \lambda_p \le \rho_{\max} \cdot B$ with $\rho_{\max} < S$ and $B > 0$, then total fabric load stays strictly below capacity:
$$\lambda_d + \lambda_p < S \cdot B \quad \text{and} \quad S \cdot B - (\lambda_d + \lambda_p) > 0.$$

**Theorem 2 (`budgeted_prefetch_cap_safety`):**
Define the `HazardPrefetch-CXL` dynamic prefetch cap $\text{cap}(\lambda_d) = \max(0, \rho_{\max} \cdot B - \lambda_d)$. For any admitted prefetch rate $\lambda_p \le \text{cap}(\lambda_d)$:
1. If $\lambda_d \le \rho_{\max} \cdot B$, then $\lambda_d + \lambda_p \le \rho_{\max} \cdot B$.
2. If $\lambda_d \ge \rho_{\max} \cdot B$, then $\lambda_p = 0$ (automatic prefetch suspension during demand bursts).

---

## 2. Online Hazard-Rate Survival Break-Even & False-Prefetch Waste Bound

For a KV prefix group $g$ at elapsed idle time $\tau$, `HazardPrefetch-CXL` estimates discrete-time hazard rates $\hat{h}_g(\tau + k)$ and lookahead reuse probability over horizon $\Delta$:
$$P_{\text{hit}}(g, \Delta) = 1 - \prod_{k=1}^{\Delta}\bigl(1 - \hat{h}_g(\tau + k)\bigr).$$
Let $C_{\text{stall}}$ be the expected on-demand stall latency saved by a prefetch hit and $C_{\text{false}}$ the opportunity/bandwidth cost of a false prefetch. In scaled integer arithmetic ($p \le S$):

**Theorem 3 (`hazard_breakeven_optimality`):**
Expected net latency savings is non-negative, i.e., $(S - p) C_{\text{false}} \le p \, C_{\text{stall}}$, if and only if
$$p \cdot (C_{\text{stall}} + C_{\text{false}}) \ge S \cdot C_{\text{false}} \iff \frac{p}{S} \ge p^*_{\text{pref}} = \frac{C_{\text{false}}}{C_{\text{stall}} + C_{\text{false}}}.$$

**Theorem 4 (`false_prefetch_waste_bound`):**
If every admitted prefetch satisfies $p_{\min} \le p \le S$, then wasted prefetch bandwidth obeys
$$(S - p)\lambda_p \le (S - p_{\min})\lambda_p,$$
bounding false-prefetch waste linearly in the calibration floor $1 - p_{\min}/S$.

---

## 3. CXL 3.1 Coherency Traffic Elimination & Zero-Copy Sharing (`CoherentPool-KV`)

Under CXL 3.1 `CXL.cache` / Back-Invalidation (`BI`), an in-place write to a shared page cached by $N_{\text{sharers}}$ hosts broadcasts $N_{\text{sharers}} - 1$ `BI-Inv` messages of size $m$ bytes:
$$\text{BI}(w, N_{\text{sharers}}, m) = w \cdot (N_{\text{sharers}} - 1) \cdot m.$$

**Theorem 5a (`immutable_prefix_zero_coherency_traffic`):**
Because `CoherentPool-KV` maps sealed prefix pages **Read-Only** (`w = 0` in-place writes) and isolates mutable decode appends in per-node private HBM3e/NVLink-C2C tail buffers,
$$\text{BI}(0, N_{\text{sharers}}, m) = 0 \quad \forall\, N_{\text{sharers}}, m \in \mathbb{N}.$$

**Theorem 5b (`mutable_cxl_writes_bi_storm_growth`):**
Conversely, for any mutable in-place CXL write workload ($w > 0, m > 0$), BI traffic grows strictly monotonically with sharer count: $1 \le s_1 < s_2 \implies \text{BI}(w, s_1, m) < \text{BI}(w, s_2, m)$.

**Theorem 6 (`zero_copy_pool_capacity_savings`):**
When $N \ge 2$ nodes share $K > 0$ common prefix pages of size $P > 0$, `CoherentPool-KV` zero-copy read-only sharing uses $K \cdot P$ bytes vs $N \cdot K \cdot P$ for per-node private copies, strictly saving $(N - 1) K P > 0$ bytes of pooled CXL 3.1 DRAM.

---

## 4. Little's Law 64B Cacheline Wall vs Coalesced 16–64 KB Pages

For CXL 3.1 link bandwidth $B_{\text{link}}$, load-store latency $L$, and outstanding transaction queue depth $Q_D$, Little's Law bounds effective throughput by $\min(B_{\text{link}}, Q_D \cdot S_{\text{xfer}} / L)$.

**Theorem 7 (`coalesced_cxl_page_beats_cacheline_wall`):**
Clearing $L$ into exact Nat arithmetic, whenever 64B cacheline random reads fall below the bandwidth-delay product ($Q_D \cdot s_{\text{line}} < B_{\text{link}} \cdot L$) while coalesced 16–64 KB pages saturate it ($B_{\text{link}} \cdot L \le Q_D \cdot s_{\text{page}}$),
$$\min(B_{\text{link}} \cdot L,\; Q_D \cdot s_{\text{line}}) < \min(B_{\text{link}} \cdot L,\; Q_D \cdot s_{\text{page}}).$$
At $B_{\text{link}} = 64\text{ GB/s}$, $L = 320\text{ ns}$, $Q_D = 64$, and 16B flit header overhead, 64B reads collapse to $10.24\text{ GB/s}$ ($6.25\times$ loss; $10.16\times$ on $128\text{ GB/s}$ CXL 3.1), whereas 32 KB coalesced pages achieve $63.97\text{ GB/s}$ ($99.95\%$ of line rate).

---

## 5. M/G/1 Tail-Latency Queueing Headroom & Tier-Asymmetry Dominance

**Theorem 8 (`tail_latency_queueing_headroom_bound`):**
By the Pollaczek-Khinchine formula, M/G/1 queueing delay scales with $\frac{\rho}{S - \rho}$. For any utilization $\rho \le \rho_{\max} < S$, exact cross-multiplication proves
$$\rho \cdot (S - \rho_{\max}) \le \rho_{\max} \cdot (S - \rho) \iff \frac{\rho}{S - \rho} \le \frac{\rho_{\max}}{S - \rho_{\max}}.$$
At $\rho_{\max} = 0.72$, the queueing multiplier is capped at $2.57\times$, whereas unbudgeted prefetching at $\rho = 0.992$ spikes it to $124\times$ ($48.2\times$ worse).

**Theorem 9 (`tier_asymmetry_placement_dominance`):**
When NVLink-C2C latency $L_{\text{C2C}} < L_{\text{CXL}}$ (150 ns vs 320 ns) and hot working-set access rate $r_{\text{hot}} > r_{\text{cold}}$, placing hot KV blocks on NVLink-C2C and cold shared prefixes on CXL 3.1 strictly minimizes total latency:
$$r_{\text{hot}} L_{\text{C2C}} + r_{\text{cold}} L_{\text{CXL}} < r_{\text{hot}} L_{\text{CXL}} + r_{\text{cold}} L_{\text{C2C}},$$
by a strict margin of $(r_{\text{hot}} - r_{\text{cold}})(L_{\text{CXL}} - L_{\text{C2C}}) > 0$.
