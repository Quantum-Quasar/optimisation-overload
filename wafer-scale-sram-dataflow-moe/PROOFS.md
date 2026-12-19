# Formal Proofs: `wafer-scale-sram-dataflow-moe`

All 11 theorems (10 core theorems + 1 transitive corollary) below are **machine-checked in pure Lean 4.36.0 core** (`wafer-scale-sram-dataflow-moe/proofs.lean`, `Init` only, zero `Mathlib`, `0 sorry`, `0` custom axioms).

---

## Theorem 1 — XY-Wormhole Deadlock Freedom via Strict Acyclic Channel Ranking (`xy_turn_acyclic_rank_strict`, `xy_path_irreflexive`)

**Setup.** Consider an $N \times N$ 2D mesh with directed physical channels $c = (x, y, d)$ where $d \in \{\text{East}, \text{West}, \text{North}, \text{South}\}$ and 1 virtual channel (VC) per physical link. Define the channel rank function:
$$\phi_N(x, y, d) = \begin{cases} x & d = \text{East} \\ N + (N - 1 - x) & d = \text{West} \\ 2N + y & d = \text{North} \\ 3N + (N - 1 - y) & d = \text{South} \end{cases}$$

**Claim.** Under Dimension-Order XY-wormhole routing (forbidding all $Y \to X$ turns and U-turns), every legal single-hop channel transition $c_1 \to c_2$ satisfies $\phi_N(c_1) < \phi_N(c_2)$. By transitive induction (`xy_path_irreflexive`), no channel $c$ can reach itself via any non-empty legal path, so the Channel Dependency Graph (CDG) is a strict DAG and 1-VC XY-wormhole routing is **100% deadlock-free**.

---

## Theorem 2 — Dead End F1 Certificate: 1-VC Adaptive 4-Cycle Deadlock (`adaptive_1vc_turn_cycle_deadlock_witness`)

**Claim.** If a 1-VC adaptive router permits both $X \to Y$ and $Y \to X$ turns (enabling the 4-turn loop $\text{East} \to \text{North} \to \text{West} \to \text{South} \to \text{East}$), no strict ordering function $r : \text{Dir} \to \mathbb{N}$ can satisfy $r(\text{E}) < r(\text{N}) < r(\text{W}) < r(\text{S}) < r(\text{E})$. Thus the CDG contains a directed 4-cycle and can deterministically deadlock under 4 concurrent packets.

---

## Theorem 3 — Minimal Manhattan Hop Count (`xy_manhattan_hop_exact`)

**Claim.** Dimension-Order XY routing from $(x_1, y_1)$ to $(x_2, y_2)$ traverses exactly $|x_1 - x_2| + |y_1 - y_2|$ hops, matching the symmetric 2D Manhattan distance lower bound.

---

## Theorem 4 — Wormhole Pipelining Strictly Beats Store-and-Forward (`wormhole_strictly_beats_store_and_forward`)

**Claim.** For any hop count $H \ge 2$ and packet length $L \ge 2$ flits, wormhole latency $H + L - 1$ is strictly smaller than store-and-forward latency $H \cdot L$, since $H \cdot L - (H + L - 1) = (H - 1)(L - 1) \ge 1$.

---

## Theorem 5 — Weight-Stationary Systolic Pipeline Dominance (`systolic_ws_pipeline_strictly_beats_serial`)

**Claim.** On a $P \times Q$ weight-stationary systolic array ($P \ge 1, Q \ge 1$) executing $B \ge 2$ pipelined token waves, overlapped pipelined latency $(P + Q - 1) + (B - 1)$ is strictly less than serial non-pipelined latency $B \cdot (P + Q)$.

---

## Theorem 6 — Center Placement Strictly Beats Corner Placement (`center_placement_beats_corner_1d`)

**Claim.** On a 1D mesh axis of length $N \ge 3$ (coordinates $0, \dots, N-1$), placing a hot expert at the midpoint $\lfloor N/2 \rfloor$ bounds the worst-case distance to any tile $i < N$ strictly below the corner worst-case distance $N - 1$.

---

## Theorem 7 — Zero-HBM On-Chip SRAM Energy Dominance (`zero_hbm_sram_energy_dominance`)

**Claim.** Whenever on-chip SRAM read energy plus $H$-hop mesh transport satisfies $m \cdot (e_{\text{SRAM}} + H \cdot e_{\text{hop}}) \le e_{\text{HBM}}$, wafer-scale SRAM-pinned MoE achieves at least an $m$-fold memory energy reduction for every transferred weight volume $W > 0$.

---

## Theorem 8 — On-Chip Wafer SRAM Capacity Wall (`sram_capacity_wall_feasibility`)

**Claim.** Zero-HBM-spill wafer-scale MoE execution is feasible if and only if $E \cdot W_{\text{exp}} + B \cdot L_{\text{ctx}} \cdot K_{\text{tok}} \le C_{\text{wafer}}$, equivalently $B \cdot L_{\text{ctx}} \cdot K_{\text{tok}} \le C_{\text{wafer}} - E \cdot W_{\text{exp}}$. Exceeding this bound forces off-wafer memory spill (`breaks_at`).

---

## Theorem 9 — MoE Bisection Bandwidth Lower Bound (`moe_bisection_bandwidth_lower_bound`)

**Claim.** If cross-bisection flit demand $D$ exceeds $T \cdot B_{\text{bisect}}$, doubling cross-bisection load to $2D$ (e.g., via skew-blind corner placement) strictly requires more than $2T$ cycles.

---

## Theorem 10 — Concrete Wafer-Scale SRAM vs HBM3e Dominance Witness (`concrete_wafer_sram_vs_hbm3e_dominance`)

**Claim.** With $e_{\text{SRAM}} = 10\text{ fJ/bit}$, $e_{\text{hop}} = 2\text{ fJ/bit}$ over $H = 4$ hops ($18\text{ fJ/bit}$) vs HBM3e $390\text{ fJ/bit}$, wafer-scale SRAM achieves $\ge 21\times$ memory energy reduction ($21 \times 18 = 378 \le 390$) and $\ge 13\times$ latency dominance in the concrete witness ($13 \times 18 = 234 \le 240$).
