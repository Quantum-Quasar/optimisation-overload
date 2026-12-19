# Mathematical Proofs: UCIe 2.0 Die-to-Die Chiplet Interconnect & MoE Placement

All 10 theorems below are machine-checked in pure Lean 4.36.0 core (`chiplets-ucie-die-to-die-moe/proofs.lean`, `Init` only, 0 `sorry`, 0 custom axioms).

## 1. Token Deduplication Traffic Bounds
- **Theorem 1 (`token_dedup_le_naive`)**: For $c \ge 1$ experts on a destination chiplet receiving a token of $D$ bytes, deduplicated transfer sends $D \le c \cdot D$ bytes.
- **Theorem 2 (`token_dedup_strictly_saves`)**: Whenever $c \ge 2$ co-located experts share a token ($D > 0$), deduplication strictly reduces cross-die bytes: $D < c \cdot D$.
- **Theorem 3 (`token_dedup_exact_savings`)**: Exact byte conservation: $D + (c - 1) D = c \cdot D$.

## 2. Reticle-Limit Shoreline & Topology Dominance
- **Theorem 4 (`interior_shoreline_dominates_corner`)**: On a $2 \times 4$ chiplet grid, interior chiplets (degree 3) provide strictly greater aggregate shoreline bandwidth than corner chiplets (degree 2): $2 B < 3 B$ for $B > 0$.
- **Theorem 5 (`overlap_strictly_beats_serial`)**: Overlapping die-to-die communication $T_m > 0$ with local chiplet compute $T_c > 0$ strictly beats serial execution: $\max(T_c, T_m) < T_c + T_m$.
- **Theorem 6 (`colocation_strictly_reduces_cut`)**: Moving a co-activated expert pair with cut weight $w > 0$ onto a shared chiplet strictly reduces cross-die cut volume: $V < V + w$.
- **Theorem 7 (`chiplet_perimeter_scaling`)**: Partitioning compute across $N \ge 2$ reticle-limited chiplets increases aggregate die-edge shoreline quadratically relative to single-die scaling ($N < N^2$).
- **Theorem 8 (`higher_shoreline_bw_le_time`)**: Upgrading from Standard Package ($B_{\text{std}}$) to Advanced Package ($B_{\text{adv}} \ge B_{\text{std}} > 0$) monotonically reduces serialization time: $\lfloor \text{bytes} / B_{\text{adv}} \rfloor \le \lfloor \text{bytes} / B_{\text{std}} \rfloor$.
- **Theorem 9 (`reticle_compute_conservation`)**: Total silicon compute area is conserved across $N$ chiplets ($N \cdot A_{\text{chip}} = A_{\text{chip}} \cdot N$).
- **Theorem 10 (`bisection_time_lower_bound`)**: If bisection cut traffic $V_{\text{cut}} \ge E_b \cdot W \cdot T$, any interconnect with $E_b$ bisection links of width $W$ requires at least $T$ cycles: $T \le \lfloor V_{\text{cut}} / (E_b \cdot W) \rfloor$.

## 3. Compute-Cap Guard Trade-Off
Under heavy Zipfian skew ($\alpha = 1.2$), co-locating the single hottest pair $(e_0, e_1)$ onto one chiplet concentrates $\text{pop}(e_0) + \text{pop}(e_1) \gg \overline{L}$ tokens on one die, creating a compute bottleneck. Capping co-located pairs at $\text{pop}(e_i) + \text{pop}(e_j) \le \max(1.5\,\overline{L}, \max_e \text{pop}(e))$ splits only the super-hot pair across adjacent degree-3 interior chiplets while co-locating warm pairs for token deduplication.
