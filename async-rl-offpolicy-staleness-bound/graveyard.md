# Falsification Graveyard: Rejected Naive Async-RL Designs

Four naive RL actor-learner designs falsified quantitatively by `sim.py` and formalized in `proofs.lean`:

## 1. Synchronous PPO/GRPO (`tau = 0` Hard Barrier)
- **Failure Mode (`hardware_wall` / straggler bubble):** Sequential rollout $\to$ learner $\to$ weight-broadcast barriers force learner GPUs to sit idle during rollout, actor GPUs to sit idle during training, and early-finishing actors to stall behind p99 CoT stragglers (`2.35×–3.10×` rollout tail, proven in `sync_bubble_elimination_strict_dominance` and `sync_straggler_bubble_amplification`).
- **Quantitative Breakdown:** GPU utilization collapses to **`28.8%`** (`64` GPUs, `1355.0 ms/step`) down to **`22.7%`** (`512` GPUs, `1716.2 ms/step`), running **`2.93×–3.64×` slower** than `StaleGuard-AsyncRL` at identical final reward (`0.982` vs. `0.979–0.980`).

## 2. Unbounded Asynchronous RL (No Staleness Cap `tau_max = inf`)
- **Failure Mode (`known_barrier` / KL collapse):** Accepting arbitrarily stale trajectories lets lag accumulate in the actor queue (`tau = 8..24+`), causing quadratic off-policy KL drift `tau^2 * eps` to breach `kl_safe_budget = 0.05` (proven in `staleness_cap_kl_monotonicity`).
- **Quantitative Breakdown:** Max KL explodes **`33×–65×`** above `StaleGuard-AsyncRL` (**`1.168`** at `64` GPUs up to **`2.272`** at `512` GPUs vs. `0.0352`), driving complete policy collapse (**`final_reward = 0.000`**, `converged = False`).

## 3. Naive Unclipped Importance Sampling (No V-Trace `c_bar` Truncation)
- **Failure Mode (`known_barrier` / exponential variance explosion):** Even with `tau <= tau_max`, sequence-level unclipped importance ratios `prod_{t=1}^T rho_t` exhibit variance `exp(2 * T * KL_tok) - 1` (proven in `unclipped_is_exceeds_ceiling`), drowning policy gradients in extreme variance spikes.
- **Quantitative Breakdown:** IS variance explodes **`400×–1,770×`** (`5.6–37.2` vs. `0.014–0.022`, far above `c_bar^2 = 2.25`), destabilizing training (`final_reward = -0.500..0.733`, `converged = False` across `64..512` GPUs).

## 4. Per-Step Weight Broadcast (`K = 1`) Under Large-Scale NCCL Overhead
- **Failure Mode (`overhead_exceeds_gain`):** Broadcasting weights after every single learner step (`K = 1`) when `K* = sqrt(T_sync / lambda) >= 2` pays full NCCL broadcast overhead every step without meaningful staleness reduction (proven in `cadence_too_frequent_strictly_suboptimal`).
- **Quantitative Breakdown:** At `512` GPUs with `80 ms` base broadcast (`212 ms` at `512` GPUs), `K = 1` inflates step latency by **`+106 ms/step`** (`+20%`) compared to `K*` while achieving identical convergence (`final_reward >= 0.97`).
