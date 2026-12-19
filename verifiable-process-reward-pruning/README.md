# `verifiable-process-reward-pruning`

**Step-Level Formal/Symbolic Verifier Pruning vs. Neural Process Reward Models (PRM)** in test-time tree search (**Best-of-N**, **Beam Search**, **MCTS**) across math and code reasoning trees, quantifying compute-optimal branching factor $k^*$, verifier latency wall $t_v^*$, and false-negative pruning cliffs.

## Problem Statement

Test-time tree search over depth-$D$ ($D = 8$, $p_{\text{step}} = 0.45$) math and code reasoning chains faces a fundamental trade-off between **verification soundness**, **wall-clock latency**, and **compute efficiency**:

1. **Unpruned Best-of-N (`best_of_n_32`):** Zero intermediate pruning means valid trajectory probability decays exponentially as $p^D = 0.45^8 \approx 0.17\%$, yielding only `4.2%` Pass@1 at `6,144.0` FLOPs/solved.
2. **Neural-PRM Beam Search (`neural_prm_beam`):** Fast (`127.4 ms`), achieving `70.8%` Pass@1 in-distribution (`sigma = 0.20`), but under OOD reward-hacking (`sigma >= 0.25`, `hack_rate >= 0.15`) it fills all beams with plausible-looking invalid traps and collapses to `0.8%` (and `0.0%` at `sigma = 0.70`).
3. **Synchronous Per-Step Heavy Symbolic Verifier (`sync_sym_step`):** Sound (`0` symbolic false negatives, `90.0%` Pass@1), but invoking a heavy symbolic/unit-test verifier synchronously on every step (`m = 1`, no pre-filter, no async batching) hits the **verifier latency wall** $t_v > t_v^*$, taking `5,602.8 ms` at $t_v = 60\text{ ms}$ and `12,701.3 ms` at $t_v = 140\text{ ms}$.

## Novel Method: `HybSym-StepPrune` (+ `HybSym-MCTS`)

`HybSym-StepPrune` (`policies.py`) pairs two stages:
1. **Stage 1 — Conservative Cheap Neural-PRM Pre-Filter:** Scores all $W \cdot k$ children (`t_prm = 0.8 ms`) and retains a conservative top fraction (`0.65`, automatically widening to `0.90` when score dispersion $\text{std} > 0.35$ signals OOD noise/hacking), avoiding premature false-negative pruning while cutting symbolic calls.
2. **Stage 2 — Asynchronous Batched Sound Symbolic Checkpoint Verifier (`m* = 2`):** Every $m^* = 2$ steps, batches surviving candidates into an asynchronous multi-worker symbolic/unit-test verification call (`75%` overlapped with GPU generation), eliminating invalid branches with **zero symbolic false negatives**.

## Headline Quantitative Results (Deterministic `seed = 42`, $D = 8$, $t_v = 60\text{ ms}$)

### 1. Core Comparison (In-Distribution vs. OOD Reward-Hacking, $N = 120$ trees)

| Regime | Method | Pass@1 | Mean Steps | Sym Calls | Sym FN | Mean Latency (ms) | FLOPs / Solved |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ID | `best_of_n_32` | 4.2% | 256.0 | 32.0 | 0 | 242.0 | 6144.0 |
| ID | `neural_prm_beam` (`W=4, k=4`) | 70.8% | 116.0 | 4.0 | 0 | 127.4 | 173.6 |
| ID | `sync_sym_step` (`m=1`) | 90.0% | 91.9 | 91.9 | 0 | 5602.8 | 102.1 |
| **ID** | **`hybsym_stepprune` (`m*=2`)** | **85.8%** | **139.7** | **64.8** | **0** | **199.1** | **172.6** |
| **ID** | **`hybsym_mcts` (`m*=2`)** | **79.2%** | **68.9** | **31.1** | **0** | **375.6** | **92.2** |
| OOD | `best_of_n_32` | 4.2% | 256.0 | 32.0 | 0 | 242.0 | 6144.0 |
| OOD | `neural_prm_beam` (`W=4, k=4`) | 0.8% | 116.0 | 4.0 | 0 | 127.4 | 14755.2 |
| OOD | `sync_sym_step` (`m=1`) | 90.0% | 91.9 | 91.9 | 0 | 5602.8 | 102.1 |
| **OOD** | **`hybsym_stepprune` (`m*=2`)** | **89.2%** | **143.7** | **92.8** | **0** | **217.8** | **170.8** |
| **OOD** | **`hybsym_mcts` (`m*=2`)** | **70.8%** | **78.2** | **39.5** | **0** | **447.8** | **117.0** |

### 2. Compute-Optimal Branching Factor $k^*$ & Graveyard Cliffs
- **Compute-Optimal Branching $k^* = 4$** (fixed budget $W \cdot k \approx 16$): `k=2 (20.0%)` → `k=3 (65.0%)` → **`k*=4 (89.2%)`** → `k=6 (85.8%)` → `k=8 (69.2%)`.
- **Verifier Latency Wall ($t_v > t_v^*$):** Synchronous per-step verification already exceeds Best-of-N (`242.0 ms`) at $t_v = 5\text{ ms}$ (`537.8 ms`) and blows up to `12,701.3 ms` at $t_v = 140\text{ ms}$ (**38.3x** slower than `HybSym-StepPrune` `331.3 ms`).
- **Neural-PRM Reward-Hacking Cliff ($\sigma > \sigma^*$):** `neural_prm_beam` drops from `82.0%` (`sigma=0.10, hack=0`) to `8.0%` (`sigma=0.25, hack=0.15`), `3.0%` (`sigma=0.45`), and `0.0%` (`sigma=0.70`), while `HybSym-StepPrune` holds `77.0%–86.0%`.
- **Over-Aggressive Beam Width `W = 1` Cliff:** At `W = 1`, `neural_prm_beam` hits `0.0%` and `HybSym-StepPrune` drops to `25.8%` (`-63.4 pp` vs `W = 4` `89.2%`).

## Machine-Checked Lean 4 Proofs (`proofs.lean`)

8 pure Lean 4 `Init` theorems (`0 sorry`, `0 import Mathlib`, `0` custom axioms):
1. `sound_verifier_zero_fn`: Sound verifier never prunes a valid step (`0` false negatives).
2. `sound_trajectory_preservation`: Valid trajectories survive multi-step checkpoint verification intact.
3. `tree_search_flop_savings`: Survival rate `p_num < 100` strictly cuts remaining generation FLOPs.
4. `verifier_latency_amortization_crossover`: `100 * t_v <= (100 - p_num) * R * c_gen` guarantees net latency savings.
5. `verifier_latency_wall_break`: `100 * t_v > (100 - p_num) * R * c_gen` strictly violates latency parity.
6. `checkpoint_interval_call_reduction`: Checking every `m >= 2` steps strictly reduces calls (`D / m < D`).
7. `hybrid_two_stage_cost_dominance`: 2-stage PRM+symbolic filter strictly beats full symbolic checking when `k * c_prm < (k - k_keep) * c_sym`.
8. `greedy_beam_w1_pruning_cliff`: Under reward hacking (`s_valid < s_hack`), `W = 1` retains `0` valid paths.

## Reproduction

```bash
$HOME/.elan/bin/lean verifiable-process-reward-pruning/proofs.lean
python3 verifiable-process-reward-pruning/verify.py
python3 -m pytest verifiable-process-reward-pruning/
```
