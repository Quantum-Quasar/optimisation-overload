# Ledger: Verifiable Process Reward Pruning in Tree-Search Test-Time Compute
- **Directory:** `verifiable-process-reward-pruning/`
- **Audit Section(s):** `Sec 6.2 / Test-Time Compute`
- **Verification Contract:** `python3 verifiable-process-reward-pruning/verify.py` (`PASS`)
- **Last Updated:** Wave 19 / Loop 1 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| `HybSym-StepPrune` (2-stage PRM pre-filter + async batched `m*=2` symbolic checkpoints) | `[PROMISING]` | OOD Pass@1 `89.2%` at `217.8 ms` (`25.7×` faster than `sync_sym_step` `5602.8 ms`, `+88.4 pp` vs `neural_prm_beam` `0.8%`, `+85.0 pp` vs Best-of-N `4.2%`); ID `85.8%` at `199.1 ms` (`28.1×` faster); `0` symbolic FN | Exact symbolic soundness (`sym_FN=0`) | Requires sound step/checkpoint verifier (Lean, SymPy, or unit-test sandbox) and `W >= 4` |
| `HybSym-MCTS` (UCT + PRM prior + `m*=2` symbolic dead-end pruning) | `[PROMISING]` | Lowest FLOPs/solved across all methods: `92.2` ID (`79.2%` Pass@1, `66.6×` better than Best-of-N) and `117.0` OOD (`70.8%` Pass@1, `12.5×` faster than `sync_sym_step`); `0` symbolic FN | Exact symbolic soundness (`sym_FN=0`) | Higher sequential wall-clock (`375–448 ms`) than batched beam search (`199–218 ms`) |
| Compute-Optimal Branching Factor $k^*$ (`W*k ~= 16`) | `[PROMISING]` | Interior optimum at `k* = 4, W* = 4` (`89.2%` Pass@1) vs `k=2` (`20.0%`), `k=3` (`65.0%`), `k=6` (`85.8%`), `k=8` (`69.2%`) | Deterministic sim | Optimum shifts with $p_{\text{step}}$ and fixed compute budget |
| Pure Lean 4 `Init` Formal Proofs (`proofs.lean`) | `[PROMISING]` | `8` machine-checked pure `Init` theorems (`0 sorry`, `0 Mathlib`, `0` custom axioms) | Machine-checked | Proves zero-FN soundness, FLOP savings, latency wall $t_v^*$, $m$-step reduction, 2-stage dominance, and $W=1$ cliff |
| Synchronous Per-Step Heavy Symbolic Verifier (`m=1`, no pre-filter/async) | `[NOT PROMISING]` | Exceeds Best-of-N latency (`242.0 ms`) at `t_v >= 5 ms` (`537.8 ms`); blows up to `5602.8 ms` (`t_v=60 ms`) and `12701.3 ms` (`t_v=140 ms`, `38.3×` slower than `HybSym-StepPrune`) | Exact soundness (`sym_FN=0`) | Synchronous per-candidate latency hits $t_v > t_v^*$ wall |
| Noisy Neural-PRM Beam Search under OOD Reward Hacking | `[NOT PROMISING]` | Collapses from `82.0%` (`sigma=0.10, hack=0`) to `8.0%` (`sigma=0.25, hack=0.15`), `3.0%` (`sigma=0.45`), and `0.0%` (`sigma=0.70, hack=0.40`) | Heuristic / noisy | Unverified PRM scores are exploited by fluent invalid reward-hacking traps |
| Over-Aggressive Greedy Beam Width `W = 1` | `[NOT PROMISING]` | At `W = 1`, `neural_prm_beam` hits `0.0%` Pass@1 and `HybSym-StepPrune` drops to `25.8%` (`-63.4 pp` vs `W = 4` `89.2%`) | Deterministic sim | Zero beam redundancy causes irreversible false-negative pruning on noisy steps |
| Unpruned Best-of-N with Final-Answer Verifier Only (`N=32`) | `[NOT PROMISING]` | `4.2%` Pass@1 at `6144.0` FLOPs/solved (`36.0×` worse than `HybSym-StepPrune`, `66.6×` worse than `HybSym-MCTS`) | Exact final check | Exponential prefix validity decay $p^D = 0.45^8 \approx 0.17\%$ wastes compute on dead trajectories |

## Reusable Verified Primitives (For Other Problems)
- **`run_hybsym_stepprune` & `run_hybsym_mcts`** (`verifiable-process-reward-pruning/policies.py`): Two-stage conservative PRM pre-filter (with dispersion-triggered OOD widening) + asynchronous batched $m^*$-step sound symbolic checkpoint verifier (`0` symbolic false negatives).
- **`ComputeConfig.theoretical_latency_wall_ms(p, R)` & `batched_sym_ms(B, async_overlap)`** (`verifiable-process-reward-pruning/search_model.py`): Closed-form verifier latency amortization crossover $t_v^* = (1 - p) \cdot R \cdot t_{\text{gen}}$ and multi-worker batching latency model.
- **Verifiable Pruning Pure Lean 4 `Init` Proof Suite** (`verifiable-process-reward-pruning/proofs.lean`): 8 reusable theorems (`sound_verifier_zero_fn`, `sound_trajectory_preservation`, `tree_search_flop_savings`, `verifier_latency_amortization_crossover`, `verifier_latency_wall_break`, `checkpoint_interval_call_reduction`, `hybrid_two_stage_cost_dominance`, `greedy_beam_w1_pruning_cliff`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `overhead_exceeds_gain`
  - **`strategy`:** Synchronous per-step heavy symbolic verification (`sync_sym_step`: `m = 1`, checking every expanded child sequentially without PRM pre-filtering or async batching).
  - **`breaks_at`:** `t_v >= 5 ms` already exceeds Best-of-N wall-clock (`537.8 ms` vs `242.0 ms`); at `t_v = 60 ms` latency explodes to `5,602.8 ms` (`25.7×` slower than `HybSym-StepPrune`), and at `t_v = 140 ms` reaches `12,701.3 ms` (`38.3×` slower); formalized analytically by $100 \cdot t_v > (100 - p_{\text{num}}) \cdot R \cdot c_{\text{gen}}$ (Lean 4 Theorem 5).
  - **`salvage`:** Symbolic soundness (`0` false negatives) and `90.0%` Pass@1 accuracy remain intact.
  - **`closeness`:** Batch symbolic checks across CPU workers, overlap `75%` asynchronously with GPU generation, check every `m* = 2` steps, and pre-filter with a conservative neural PRM (`HybSym-StepPrune`).
- **`kind`:** `regime_inversion`
  - **`strategy`:** Standalone Neural-PRM Beam Search (`neural_prm_beam`, `W = 4, k = 4`) without intermediate formal verification.
  - **`breaks_at`:** OOD noise & reward-hacking threshold `sigma >= 0.25` with `hack_rate >= 0.15` (`Pass@1` crashes from `82.0%` at `sigma = 0.10, hack = 0` to `8.0%` at `sigma = 0.25`, `3.0%` at `sigma = 0.45`, and `0.0%` at `sigma = 0.70`).
  - **`salvage`:** Retains strong ID performance (`70.8%–82.0%` Pass@1 at `127.4 ms`) when `sigma <= 0.20` and `hack_rate = 0`, and serves as an effective Stage-1 pre-filter.
  - **`closeness`:** Pair with Stage-2 sound symbolic checkpointing every `m* = 2` steps and widen Stage-1 retention whenever PRM score dispersion exceeds `0.35`.
- **`kind`:** `counterexample`
  - **`strategy`:** Over-aggressive greedy beam width `W = 1` (`prm_w1` / `hybsym_w1`) to minimize FLOPs per step.
  - **`breaks_at`:** `W = 1` under OOD noise (`sigma = 0.50, hack_rate = 0.35`): `neural_prm_beam` collapses to `0.0%` Pass@1 and even `HybSym-StepPrune` drops to `25.8%` (`-63.4 pp` vs `W = 4` `89.2%`; Lean 4 Theorem 8).
  - **`salvage`:** Low per-problem latency (`102.9 ms`) and low FLOPs/step (`30.4` steps).
  - **`closeness`:** Maintain beam width `W >= 4` at compute-optimal branching `k* = 4` so sound Stage-2 verification can rescue valid paths outranked by reward-hacking traps.
- **`kind`:** `known_barrier`
  - **`strategy`:** Unpruned Best-of-N (`best_of_n_32`) with final-answer verification only.
  - **`breaks_at`:** Multi-step depth `D = 8` with `p_step = 0.45`: end-to-end validity decays exponentially as $p^D = 0.45^8 \approx 0.0017$, yielding `4.2%` Pass@1 at `6,144.0` FLOPs/solved.
  - **`salvage`:** Zero intermediate verifier engineering and trivial GPU batching.
  - **`closeness`:** Only competitive on shallow reasoning (`D <= 2`) or high per-step accuracy (`p_step >= 0.85`).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Extend `HybSym-StepPrune` to adaptive checkpoint intervals $m^*(d)$ that verify more frequently at shallow depths (high remaining $R \cdot t_{\text{gen}}$) and skip checkpoints near leaves.
- [ ] Compose `HybSym-StepPrune` with `ttc-budget-forcing-lab` to dynamically allocate `W` and `k*` based on online symbolic survival rate $\hat{p}$.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Sec 6.2 (Test-Time Compute):** `[Empirical Note — Promising]` `HybSym-StepPrune` (conservative neural-PRM pre-filter + async batched `m*=2` sound symbolic checkpoints) achieves `89.2%` OOD Pass@1 at `217.8 ms` (`25.7×` faster than synchronous per-step symbolic verification `5602.8 ms`, `+88.4 pp` over reward-hacked Neural-PRM `0.8%`, `0` symbolic false negatives) with compute-optimal branching `k* = 4`, backed by 8 pure Lean 4 `Init` theorems.
- **Sec 6.2 (Test-Time Compute):** `[Empirical Note — Not Promising / Falsified]` Synchronous per-step symbolic verification (`t_v >= 5 ms` exceeds Best-of-N; `12,701 ms` at `t_v = 140 ms`), standalone Neural-PRM Beam Search under OOD reward hacking (`<= 8.0%` at `sigma >= 0.25`), and greedy `W = 1` pruning (`0.0%–25.8%` Pass@1) all break past sharp thresholds.
