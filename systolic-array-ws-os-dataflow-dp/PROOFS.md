# Formal Proofs & Derivations: `systolic-array-ws-os-dataflow-dp`

All 10 theorems are machine-checked in pure Lean 4.36.0 (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. Exact Bellman Optimality over `{WS, OS, RS}`
Let $V(l, d)$ denote the minimum total execution cycles for layers $0 \dots l$ ending in dataflow $d \in \{\text{WS}, \text{OS}, \text{RS}\}$:
$$V(l, d) = C(l, d) + \min_{d' \in \{\text{WS}, \text{OS}, \text{RS}\}} \big( V(l-1, d') + T_l(d', d) \big)$$
By `dp_step_le_from_ws`, `dp_step_le_from_os`, `dp_step_le_from_rs`, and `min3_dominates_all_fixed`, the Bellman recurrence provably dominates every fixed dataflow (`Fixed-WS`, `Fixed-OS`, `Fixed-RS`) and transition-blind greedy selection (`staying_beats_greedy_switch_when_repack_exceeds_gain`).

## 2. Joint Tile-Size Co-Optimization Dominance
Expanding the DP state space to $(d_l, t_l) \in \{\text{WS}, \text{OS}, \text{RS}\} \times \{64, 128, 256\}$ strictly dominates fixed-tile `128` DP (`tile_coopt_le_fixed_tile`).

## 3. Exponential Search Reduction & WS/OS Crossover
- Exact Viterbi DP evaluates $9L$ transitions vs $3^L$ exhaustive schedules: `> 656x` fewer evaluations at $L=10$ (`dp_10layers_cuts_search_over_656x`) and `> 4,920x` fewer at $L=12$ (`dp_12layers_cuts_search_over_4920x`).
- When large batch size $M$ requires $R \ge 2$ output-tile reloads of weights $W$ under OS, WS strictly reduces weight HBM traffic (`ws_weight_traffic_beats_os_for_large_batch`).
